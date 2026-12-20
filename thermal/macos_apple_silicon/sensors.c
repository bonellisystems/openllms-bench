/*
 * Read-only GPU thermal-cap & power telemetry sampler for Apple Silicon Macs.
 *
 * STRICT READ-ONLY GUARANTEES:
 *   - Never writes to AppleSMC, never modifies fan speed/mode, never changes any system setting.
 *   - AppleSMC commands strictly restricted to:
 *       5 (kSMCReadKey), 8 (kSMCGetKeyFromIndex), 9 (kSMCGetKeyInfo).
 *   - No sudo, no root, no kexts, no launch daemons.
 *
 * Build:
 *   clang -O2 -Wall -Wextra -o sensors sensors.c -framework CoreFoundation -framework IOKit -lIOReport
 */

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <math.h>
#include <notify.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ---------------- IOReport private API declarations ---------------- */
typedef struct IOReportSubscriptionRef *IOReportSubscriptionRef;

extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group,
                                                   CFStringRef subgroup,
                                                   uint64_t a,
                                                   uint64_t b,
                                                   uint64_t c);
extern void IOReportMergeChannels(CFDictionaryRef a, CFDictionaryRef b, CFTypeRef nil_arg);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *a,
                                                          CFMutableDictionaryRef desiredChannels,
                                                          CFMutableDictionaryRef *subbedChannels,
                                                          uint64_t channel_id,
                                                          CFTypeRef b);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef iorsub,
                                             CFMutableDictionaryRef subbedChannels,
                                             CFTypeRef a);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef prev,
                                                  CFDictionaryRef cur,
                                                  CFTypeRef a);
extern void IOReportIterate(CFDictionaryRef samples, int (^block)(CFDictionaryRef channel));
extern int IOReportChannelGetFormat(CFDictionaryRef ch);
extern CFStringRef IOReportChannelGetGroup(CFDictionaryRef ch);
extern CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef ch);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef ch);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef ch);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef ch, int32_t idx);
extern int32_t IOReportStateGetCount(CFDictionaryRef ch);
extern CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef ch, int32_t idx);
extern int64_t IOReportStateGetResidency(CFDictionaryRef ch, int32_t idx);

/* ---------------- IOHIDEventSystem private API declarations ---------------- */
typedef struct __IOHIDEventSystemClient *IOHIDEventSystemClientRef;
typedef struct __IOHIDServiceClient *IOHIDServiceClientRef;
typedef struct __IOHIDEvent *IOHIDEventRef;

extern IOHIDEventSystemClientRef IOHIDEventSystemClientCreate(CFAllocatorRef allocator);
extern int IOHIDEventSystemClientSetMatching(IOHIDEventSystemClientRef client, CFDictionaryRef match);
extern CFArrayRef IOHIDEventSystemClientCopyServices(IOHIDEventSystemClientRef client);
extern CFTypeRef IOHIDServiceClientCopyProperty(IOHIDServiceClientRef service, CFStringRef key);
extern IOHIDEventRef IOHIDServiceClientCopyEvent(IOHIDServiceClientRef service,
                                                 int64_t type,
                                                 int32_t options,
                                                 int64_t depth);
extern double IOHIDEventGetFloatValue(IOHIDEventRef event, int32_t field);

/* ---------------- AppleSMC READ-ONLY definitions ---------------- */
/* ONLY commands 5, 8, and 9 are defined or ever used. Never command 6 (write). */
enum {
    kSMCSelectorYPCEvent = 2,
    kSMCReadKey          = 5,
    kSMCGetKeyFromIndex  = 8,
    kSMCGetKeyInfo       = 9
};

typedef struct {
    char     major;
    char     minor;
    char     build;
    char     reserved[1];
    uint16_t release;
} SMCKeyData_vers_t;

typedef struct {
    uint16_t version;
    uint16_t length;
    uint32_t cpuPLimit;
    uint32_t gpuPLimit;
    uint32_t memPLimit;
} SMCKeyData_pLimitData_t;

typedef struct {
    uint32_t dataSize;
    uint32_t dataType;
    char     dataAttributes;
} SMCKeyData_keyInfo_t;

typedef struct {
    uint32_t                key;
    SMCKeyData_vers_t       vers;
    SMCKeyData_pLimitData_t pLimitData;
    SMCKeyData_keyInfo_t    keyInfo;
    char                    result;
    char                    status;
    char                    data8;
    uint32_t                data32;
    uint8_t                 bytes[32];
} SMCKeyData_t;

_Static_assert(sizeof(SMCKeyData_t) == 80, "SMCKeyData_t must be exactly 80 bytes");

typedef struct {
    uint32_t key;
    char     name[5];
    uint32_t dataSize;
    uint32_t dataType;
} SMCKeyEntry;

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static double wall_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double mono_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t fourcc(const char s[4]) {
    return ((uint32_t)(uint8_t)s[0] << 24) |
           ((uint32_t)(uint8_t)s[1] << 16) |
           ((uint32_t)(uint8_t)s[2] << 8)  |
           ((uint32_t)(uint8_t)s[3]);
}

static void fourcc_to_str(uint32_t v, char out[5]) {
    out[0] = (char)((v >> 24) & 0xff);
    out[1] = (char)((v >> 16) & 0xff);
    out[2] = (char)((v >> 8)  & 0xff);
    out[3] = (char)(v & 0xff);
    out[4] = '\0';
}

static bool cfstr_to_cstr(CFStringRef s, char *buf, size_t len) {
    if (!s || len == 0) return false;
    buf[0] = '\0';
    return CFStringGetCString(s, buf, (CFIndex)len, kCFStringEncodingUTF8);
}

static void json_print_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\b': fputs("\\b", fp);  break;
            case '\f': fputs("\\f", fp);  break;
            case '\n': fputs("\\n", fp);  break;
            case '\r': fputs("\\r", fp);  break;
            case '\t': fputs("\\t", fp);  break;
            default:
                if (*p < 0x20) {
                    fprintf(fp, "\\u%04x", (unsigned)*p);
                } else {
                    fputc((int)*p, fp);
                }
        }
    }
    fputc('"', fp);
}

/* ---------------- AppleSMC Read-Only Helpers ---------------- */

static kern_return_t smc_call_ro(io_connect_t conn, const SMCKeyData_t *in, SMCKeyData_t *out) {
    /* Runtime safeguard: strictly enforce read-only SMC commands (5, 8, 9). */
    if (in->data8 != kSMCReadKey &&
        in->data8 != kSMCGetKeyFromIndex &&
        in->data8 != kSMCGetKeyInfo) {
        return kIOReturnNotPermitted;
    }
    size_t out_size = sizeof(SMCKeyData_t);
    memset(out, 0, sizeof(*out));
    return IOConnectCallStructMethod(conn, kSMCSelectorYPCEvent, in, sizeof(*in), out, &out_size);
}

static bool smc_get_key_info(io_connect_t conn, uint32_t key, SMCKeyData_keyInfo_t *info) {
    SMCKeyData_t in, out;
    memset(&in, 0, sizeof(in));
    in.key = key;
    in.data8 = kSMCGetKeyInfo;
    if (smc_call_ro(conn, &in, &out) != KERN_SUCCESS || out.result != 0) return false;
    *info = out.keyInfo;
    return true;
}

static bool smc_read_key(io_connect_t conn, uint32_t key, uint32_t dataSize, uint8_t bytes[32]) {
    SMCKeyData_t in, out;
    memset(&in, 0, sizeof(in));
    in.key = key;
    in.keyInfo.dataSize = dataSize;
    in.data8 = kSMCReadKey;
    if (smc_call_ro(conn, &in, &out) != KERN_SUCCESS || out.result != 0) return false;
    memcpy(bytes, out.bytes, 32);
    return true;
}

static bool smc_decode_float(uint32_t dataType, uint32_t dataSize, const uint8_t bytes[32], double *val) {
    if (dataType == fourcc("flt ") && dataSize == 4) {
        float f = 0.0f;
        memcpy(&f, bytes, 4);
        if (!isfinite(f)) return false;
        *val = (double)f;
        return true;
    }
    if (dataType == fourcc("fpe2") && dataSize == 2) {
        uint16_t raw = ((uint16_t)bytes[0] << 8) | (uint16_t)bytes[1];
        *val = (double)raw / 4.0;
        return true;
    }
    return false;
}

static bool is_explicit_smc_key(const char name[5]) {
    static const char *const wanted[] = {
        "F0Ac", "F1Ac", "F0Tg", "F1Tg", "F0Mn", "F0Mx", "TVDG", "TVS1", "PD0R"
    };
    for (size_t i = 0; i < sizeof(wanted) / sizeof(wanted[0]); i++) {
        if (strcmp(name, wanted[i]) == 0) return true;
    }
    return false;
}

static io_connect_t smc_open_and_scan(SMCKeyEntry **out_keys, size_t *out_count) {
    *out_keys = NULL;
    *out_count = 0;

    CFMutableDictionaryRef match = IOServiceMatching("AppleSMC");
    if (!match) return 0;

    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, match);
    if (!svc) {
        fprintf(stderr, "[sensors] AppleSMC service not found (skipping SMC).\n");
        return 0;
    }

    io_connect_t conn = 0;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS || !conn) {
        fprintf(stderr, "[sensors] AppleSMC IOServiceOpen failed without root (kr=0x%x); skipping SMC.\n", kr);
        return 0;
    }

    SMCKeyData_keyInfo_t kinfo;
    uint8_t buf[32];
    uint32_t total_keys = 0;
    if (smc_get_key_info(conn, fourcc("#KEY"), &kinfo) &&
        kinfo.dataSize >= 4 &&
        smc_read_key(conn, fourcc("#KEY"), kinfo.dataSize, buf)) {
        total_keys = ((uint32_t)buf[0] << 24) |
                     ((uint32_t)buf[1] << 16) |
                     ((uint32_t)buf[2] << 8)  |
                     ((uint32_t)buf[3]);
    } else {
        fprintf(stderr, "[sensors] Could not read #KEY count from AppleSMC (skipping SMC scan).\n");
        IOServiceClose(conn);
        return 0;
    }

    size_t cap = 512;
    SMCKeyEntry *list = calloc(cap, sizeof(SMCKeyEntry));
    if (!list) {
        IOServiceClose(conn);
        return 0;
    }
    size_t n = 0;
    const uint32_t type_flt  = fourcc("flt ");
    const uint32_t type_fpe2 = fourcc("fpe2");

    for (uint32_t idx = 0; idx < total_keys; idx++) {
        SMCKeyData_t in, out;
        memset(&in, 0, sizeof(in));
        in.data8 = kSMCGetKeyFromIndex;
        in.data32 = idx;
        if (smc_call_ro(conn, &in, &out) != KERN_SUCCESS || out.result != 0) continue;

        char name[5];
        fourcc_to_str(out.key, name);
        char c0 = name[0];
        bool candidate = (c0 == 'T' || c0 == 'P' || c0 == 'F');
        if (!candidate) continue;

        SMCKeyData_keyInfo_t info;
        if (!smc_get_key_info(conn, out.key, &info)) continue;

        bool keep = (info.dataType == type_flt && info.dataSize == 4);
        if (!keep && is_explicit_smc_key(name) && info.dataType == type_fpe2 && info.dataSize == 2) {
            keep = true;
        }
        if (!keep) continue;

        if (n == cap) {
            cap *= 2;
            SMCKeyEntry *tmp = realloc(list, cap * sizeof(SMCKeyEntry));
            if (!tmp) break;
            list = tmp;
        }
        list[n].key = out.key;
        memcpy(list[n].name, name, 5);
        list[n].dataSize = info.dataSize;
        list[n].dataType = info.dataType;
        n++;
    }

    *out_keys = list;
    *out_count = n;
    return conn;
}

/* ---------------- IOReport State Capture ---------------- */

typedef struct {
    char    name[64];
    int64_t residency;
} StateItem;

typedef struct {
    bool      found;
    int       count;
    StateItem items[64];
} StateMap;

typedef struct {
    bool     has_gpu_energy;
    double   gpu_w;
    char     energy_unit[32];
    StateMap gpuph;
    StateMap bstgpuph;
    StateMap gpu_cltm;
} IOReportReading;

static double energy_unit_scale_to_joules(const char *unit) {
    /* Trim leading/trailing whitespace */
    while (*unit == ' ' || *unit == '\t') unit++;
    if (strncmp(unit, "nJ", 2) == 0) return 1e-9;
    if (strncmp(unit, "uJ", 2) == 0 || strncmp(unit, "\xc2\xb5J", 3) == 0) return 1e-6;
    if (strncmp(unit, "mJ", 2) == 0) return 1e-3;
    if (unit[0] == 'J' && (unit[1] == '\0' || unit[1] == ' ')) return 1.0;
    /* Default fallback if Apple returns empty unit on Energy Model: nJ */
    return 1e-9;
}

static void capture_state_map(CFDictionaryRef ch, StateMap *dst) {
    dst->found = true;
    dst->count = 0;
    int32_t cnt = IOReportStateGetCount(ch);
    if (cnt > 64) cnt = 64;
    for (int32_t i = 0; i < cnt; i++) {
        CFStringRef nm = IOReportStateGetNameForIndex(ch, i);
        int64_t res = IOReportStateGetResidency(ch, i);
        char name_buf[64];
        if (!cfstr_to_cstr(nm, name_buf, sizeof(name_buf)) || name_buf[0] == '\0') {
            snprintf(name_buf, sizeof(name_buf), "S%d", i);
        }
        strncpy(dst->items[dst->count].name, name_buf, sizeof(dst->items[0].name) - 1);
        dst->items[dst->count].name[sizeof(dst->items[0].name) - 1] = '\0';
        dst->items[dst->count].residency = res;
        dst->count++;
    }
}

static void print_state_map_json(FILE *fp, const StateMap *m) {
    if (!m->found) {
        fputs("null", fp);
        return;
    }
    fputc('{', fp);
    for (int i = 0; i < m->count; i++) {
        if (i > 0) fputc(',', fp);
        json_print_escaped(fp, m->items[i].name);
        fprintf(fp, ":%lld", (long long)m->items[i].residency);
    }
    fputc('}', fp);
}

/* ---------------- HID Temperature Sampling ---------------- */

static size_t print_hid_temps_json(FILE *fp, IOHIDEventSystemClientRef hid) {
    if (!hid) {
        fputs("{}", fp);
        return 0;
    }
    CFArrayRef services = IOHIDEventSystemClientCopyServices(hid);
    if (!services) {
        fputs("{}", fp);
        return 0;
    }

    CFIndex n = CFArrayGetCount(services);
    size_t valid_count = 0;
    bool first = true;
    fputc('{', fp);

    /* Track used names to avoid duplicate JSON keys if two sensors share a Product string */
    char **seen = calloc((size_t)(n > 0 ? n : 1), sizeof(char *));
    size_t seen_n = 0;

    for (CFIndex i = 0; i < n; i++) {
        IOHIDServiceClientRef svc = (IOHIDServiceClientRef)CFArrayGetValueAtIndex(services, i);
        if (!svc) continue;

        IOHIDEventRef ev = IOHIDServiceClientCopyEvent(svc, 15 /* Temperature */, 0, 0);
        if (!ev) continue;
        double temp = IOHIDEventGetFloatValue(ev, 15 << 16);
        CFRelease(ev);

        if (!isfinite(temp) || temp < -40.0 || temp > 200.0) continue;

        CFTypeRef prod = IOHIDServiceClientCopyProperty(svc, CFSTR("Product"));
        char base_name[128];
        if (prod && CFGetTypeID(prod) == CFStringGetTypeID() &&
            cfstr_to_cstr((CFStringRef)prod, base_name, sizeof(base_name)) &&
            base_name[0] != '\0') {
            /* ok */
        } else {
            snprintf(base_name, sizeof(base_name), "HID_%ld", (long)i);
        }
        if (prod) CFRelease(prod);

        /* Deduplicate identical product names deterministically */
        char unique_name[144];
        snprintf(unique_name, sizeof(unique_name), "%s", base_name);
        int dup = 1;
        while (true) {
            bool exists = false;
            for (size_t j = 0; j < seen_n; j++) {
                if (strcmp(seen[j], unique_name) == 0) {
                    exists = true;
                    break;
                }
            }
            if (!exists) break;
            dup++;
            snprintf(unique_name, sizeof(unique_name), "%s#%d", base_name, dup);
        }
        if (seen) {
            seen[seen_n] = strdup(unique_name);
            if (seen[seen_n]) seen_n++;
        }

        if (!first) fputc(',', fp);
        first = false;
        json_print_escaped(fp, unique_name);
        fprintf(fp, ":%.2f", temp);
        valid_count++;
    }

    fputc('}', fp);
    if (seen) {
        for (size_t j = 0; j < seen_n; j++) free(seen[j]);
        free(seen);
    }
    CFRelease(services);
    return valid_count;
}

int main(int argc, char **argv) {
    double interval_s = 0.5;
    int max_samples = 0; /* 0 = unlimited until signal */

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--interval") == 0 && i + 1 < argc) {
            interval_s = atof(argv[++i]);
            if (!isfinite(interval_s) || interval_s < 0.1) interval_s = 0.1;
        } else if (strcmp(argv[i], "--count") == 0 && i + 1 < argc) {
            max_samples = atoi(argv[++i]);
        }
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, on_signal);

    /* 1. Subscribe to IOReport: Energy Model + GPU Stats */
    CFDictionaryRef ch_energy = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
    CFDictionaryRef ch_gpu    = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), NULL, 0, 0, 0);
    CFMutableDictionaryRef merged = NULL;
    IOReportSubscriptionRef sub = NULL;
    CFMutableDictionaryRef subbed = NULL;

    if (ch_energy && ch_gpu) {
        merged = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch_energy);
        IOReportMergeChannels(merged, ch_gpu, NULL);
    } else if (ch_energy) {
        merged = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch_energy);
    } else if (ch_gpu) {
        merged = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch_gpu);
    }
    if (ch_energy) CFRelease(ch_energy);
    if (ch_gpu) CFRelease(ch_gpu);

    if (merged) {
        sub = IOReportCreateSubscription(NULL, merged, &subbed, 0, NULL);
        CFRelease(merged);
    }
    if (!sub || !subbed) {
        fprintf(stderr, "[sensors] Warning: IOReportCreateSubscription failed; IOReport channels unavailable.\n");
    }

    /* 2. Thermal pressure notify token */
    int therm_token = -1;
    uint32_t therm_rc = notify_register_check("com.apple.system.thermalpressurelevel", &therm_token);
    if (therm_rc != NOTIFY_STATUS_OK) {
        fprintf(stderr, "[sensors] Warning: notify_register_check(thermalpressurelevel) failed (%u).\n", therm_rc);
        therm_token = -1;
    }

    /* 3. HID temperature sensors */
    IOHIDEventSystemClientRef hid = IOHIDEventSystemClientCreate(kCFAllocatorDefault);
    size_t init_hid_count = 0;
    if (hid) {
        int page = 0xff00;
        int usage = 5;
        CFNumberRef n_page  = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &page);
        CFNumberRef n_usage = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &usage);
        const void *keys[2] = { CFSTR("PrimaryUsagePage"), CFSTR("PrimaryUsage") };
        const void *vals[2] = { n_page, n_usage };
        CFDictionaryRef match = CFDictionaryCreate(kCFAllocatorDefault, keys, vals, 2,
                                                   &kCFTypeDictionaryKeyCallBacks,
                                                   &kCFTypeDictionaryValueCallBacks);
        IOHIDEventSystemClientSetMatching(hid, match);
        CFRelease(match);
        CFRelease(n_page);
        CFRelease(n_usage);

        CFArrayRef svcs = IOHIDEventSystemClientCopyServices(hid);
        if (svcs) {
            init_hid_count = (size_t)CFArrayGetCount(svcs);
            CFRelease(svcs);
        }
    } else {
        fprintf(stderr, "[sensors] Warning: IOHIDEventSystemClientCreate failed; skipping HID temps.\n");
    }

    /* 4. AppleSMC read-only connection & key table */
    SMCKeyEntry *smc_keys = NULL;
    size_t smc_count = 0;
    io_connect_t smc_conn = smc_open_and_scan(&smc_keys, &smc_count);

    /* Initial baseline IOReport sample */
    CFDictionaryRef prev_samples = (sub && subbed) ? IOReportCreateSamples(sub, subbed, NULL) : NULL;
    double prev_mono = mono_now_s();

    bool printed_discovery = false;
    int sample_idx = 0;

    while (!g_stop) {
        /* Sleep in short slices so Ctrl-C / SIGTERM exits promptly */
        double target = prev_mono + interval_s;
        while (!g_stop) {
            double rem = target - mono_now_s();
            if (rem <= 0.0) break;
            useconds_t us = (useconds_t)((rem > 0.05 ? 0.05 : rem) * 1e6);
            usleep(us);
        }
        if (g_stop) break;

        double now_mono = mono_now_s();
        double now_wall = wall_now_s();
        double dt = now_mono - prev_mono;
        if (dt <= 0.0) dt = interval_s;
        prev_mono = now_mono;

        __block IOReportReading ior;
        memset(&ior, 0, sizeof(ior));

        if (sub && subbed && prev_samples) {
            CFDictionaryRef cur = IOReportCreateSamples(sub, subbed, NULL);
            if (cur) {
                CFDictionaryRef delta = IOReportCreateSamplesDelta(prev_samples, cur, NULL);
                if (delta) {
                    IOReportIterate(delta, ^int(CFDictionaryRef ch) {
                        char grp[64] = {0}, subg[96] = {0}, name[96] = {0}, unit[32] = {0};
                        cfstr_to_cstr(IOReportChannelGetGroup(ch), grp, sizeof(grp));
                        cfstr_to_cstr(IOReportChannelGetSubGroup(ch), subg, sizeof(subg));
                        cfstr_to_cstr(IOReportChannelGetChannelName(ch), name, sizeof(name));
                        cfstr_to_cstr(IOReportChannelGetUnitLabel(ch), unit, sizeof(unit));

                        if (strcmp(grp, "Energy Model") == 0 && strcmp(name, "GPU Energy") == 0) {
                            int64_t raw = IOReportSimpleGetIntegerValue(ch, 0);
                            double scale = energy_unit_scale_to_joules(unit);
                            ior.has_gpu_energy = true;
                            ior.gpu_w = ((double)raw * scale) / dt;
                            strncpy(ior.energy_unit, unit, sizeof(ior.energy_unit) - 1);
                        } else if (strcmp(grp, "GPU Stats") == 0) {
                            if (strcmp(subg, "GPU Performance States") == 0 &&
                                strcmp(name, "GPUPH") == 0) {
                                capture_state_map(ch, &ior.gpuph);
                            } else if (strcmp(subg, "GPU Boost Controller Performance States") == 0 &&
                                       strcmp(name, "BSTGPUPH") == 0) {
                                capture_state_map(ch, &ior.bstgpuph);
                            } else if (strcmp(subg, "CLTM-induced GPU Performance States") == 0 &&
                                       strcmp(name, "GPU_CLTM") == 0) {
                                capture_state_map(ch, &ior.gpu_cltm);
                            }
                        }
                        return 0;
                    });
                    CFRelease(delta);
                }
                CFRelease(prev_samples);
                prev_samples = cur;
            }
        }

        if (!printed_discovery) {
            fprintf(stderr,
                    "[sensors] discovery: GPU_Energy=%s(unit=%s) GPUPH=%s BSTGPUPH=%s GPU_CLTM=%s hid_services=%zu smc_keys=%zu\n",
                    ior.has_gpu_energy ? "ok" : "missing",
                    ior.energy_unit[0] ? ior.energy_unit : "n/a",
                    ior.gpuph.found ? "ok" : "missing",
                    ior.bstgpuph.found ? "ok" : "missing",
                    ior.gpu_cltm.found ? "ok" : "missing",
                    init_hid_count,
                    smc_count);
            fflush(stderr);
            printed_discovery = true;
        }

        /* Thermal pressure */
        uint64_t therm_level = 0;
        bool has_therm = false;
        if (therm_token >= 0 && notify_get_state(therm_token, &therm_level) == NOTIFY_STATUS_OK) {
            has_therm = true;
        }

        /* Emit one JSON line per sample */
        fprintf(stdout, "{\"t\":%.3f,\"dt\":%.4f", now_wall, dt);

        if (ior.has_gpu_energy && isfinite(ior.gpu_w)) {
            fprintf(stdout, ",\"gpu_w\":%.3f,\"gpu_energy_unit\":", ior.gpu_w);
            json_print_escaped(stdout, ior.energy_unit);
        } else {
            fputs(",\"gpu_w\":null,\"gpu_energy_unit\":null", stdout);
        }

        fputs(",\"gpuph\":", stdout);
        print_state_map_json(stdout, &ior.gpuph);

        fputs(",\"bstgpuph\":", stdout);
        print_state_map_json(stdout, &ior.bstgpuph);

        fputs(",\"gpu_cltm\":", stdout);
        print_state_map_json(stdout, &ior.gpu_cltm);

        if (has_therm) {
            fprintf(stdout, ",\"thermal_pressure\":%llu", (unsigned long long)therm_level);
        } else {
            fputs(",\"thermal_pressure\":null", stdout);
        }

        fputs(",\"hid\":", stdout);
        print_hid_temps_json(stdout, hid);

        /* AppleSMC every 4th sample (sample_idx % 4 == 0) */
        if ((sample_idx % 4) == 0 && smc_conn && smc_keys && smc_count > 0) {
            fputs(",\"smc\":{", stdout);
            bool first_smc = true;
            for (size_t i = 0; i < smc_count; i++) {
                uint8_t bytes[32];
                double val = 0.0;
                if (!smc_read_key(smc_conn, smc_keys[i].key, smc_keys[i].dataSize, bytes)) continue;
                if (!smc_decode_float(smc_keys[i].dataType, smc_keys[i].dataSize, bytes, &val)) continue;
                if (!first_smc) fputc(',', stdout);
                first_smc = false;
                json_print_escaped(stdout, smc_keys[i].name);
                fprintf(stdout, ":%.3f", val);
            }
            fputc('}', stdout);
        } else {
            fputs(",\"smc\":null", stdout);
        }

        fputs("}\n", stdout);
        fflush(stdout);

        sample_idx++;
        if (max_samples > 0 && sample_idx >= max_samples) break;
    }

    if (prev_samples) CFRelease(prev_samples);
    if (subbed) CFRelease(subbed);
    if (sub) CFRelease(sub);
    if (hid) CFRelease(hid);
    if (therm_token >= 0) notify_cancel(therm_token);
    if (smc_conn) IOServiceClose(smc_conn);
    free(smc_keys);
    return 0;
}
