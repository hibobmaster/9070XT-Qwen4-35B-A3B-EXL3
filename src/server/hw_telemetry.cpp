#include "server/hw_telemetry.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <mutex>

namespace qwen4 {

namespace {

#ifdef _WIN32

// ADL PMLog sensor payload: ADLSingleSensorData[256] (adl_structures.h).
struct AdlSingleSensorData {
    int supported;
    int value;
};
struct AdlPMLogDataOutput {
    int size;
    AdlSingleSensorData sensors[256];
};

using AdlMallocFn = void* (__cdecl*)(int);
using AdlMainControlCreateFn = int (__cdecl*)(AdlMallocFn, int, void**);
using AdlQueryPMLogFn = int (__cdecl*)(void*, int, AdlPMLogDataOutput*);

void* __cdecl adl_alloc(int size) {
    return LocalAlloc(LMEM_FIXED, static_cast<SIZE_T>(size));
}

// Selected sensor ids from ADL's ADL_PMLOG_SENSORS enum (adl_defines.h).
constexpr int kSensorGfxClk = 1;
constexpr int kSensorMemClk = 2;
constexpr int kSensorTempEdge = 8;
constexpr int kSensorTempMem = 9;
constexpr int kSensorFanRpm = 14;
constexpr int kSensorFanPct = 15;
constexpr int kSensorSocPower = 17;
constexpr int kSensorActivityGfx = 19;
constexpr int kSensorAsicPower = 23;
constexpr int kSensorTempHotspot = 27;
constexpr int kSensorTempGfx = 28;
constexpr int kSensorTempSoc = 29;
constexpr int kSensorGfxPower = 30;
constexpr int kSensorBoardPower = 73;  // RX 7000/9000 total board power (W)

struct AdlState {
    std::mutex mu;
    bool tried = false;
    bool ok = false;
    void* ctx = nullptr;
    AdlQueryPMLogFn query = nullptr;
    int dgpu_idx = -1;
    int igpu_idx = -1;
    bool dgpu_has_board = false;
};

AdlState& adl_state() {
    static AdlState s;
    return s;
}

bool ensure_adl_locked(AdlState& st) {
    if (st.tried) return st.ok;
    st.tried = true;
    HMODULE mod = LoadLibraryA("atiadlxx.dll");
    if (!mod) return false;
    auto create_fn = reinterpret_cast<AdlMainControlCreateFn>(
        reinterpret_cast<void*>(GetProcAddress(mod, "ADL2_Main_Control_Create")));
    auto query_fn = reinterpret_cast<AdlQueryPMLogFn>(
        reinterpret_cast<void*>(GetProcAddress(mod, "ADL2_New_QueryPMLogData_Get")));
    if (!create_fn || !query_fn) return false;
    void* ctx = nullptr;
    if (create_fn(adl_alloc, 1, &ctx) != 0 || ctx == nullptr) return false;
    st.ctx = ctx;
    st.query = query_fn;

    // ADL exposes the same physical adapter at several indices (per display
    // path), so take the first index matching each device's sensor signature:
    //   dGPU (RX 9070 XT): BOARD_POWER(73) or EDGE temp(8) + fan(14); no ASIC_POWER.
    //   APU / iGPU: ASIC_POWER(23) + GFX_POWER(30), no edge temp/fan.
    for (int idx = 0; idx < 16; ++idx) {
        AdlPMLogDataOutput out{};
        if (query_fn(ctx, idx, &out) != 0) continue;
        const bool board = out.sensors[kSensorBoardPower].supported != 0;
        const bool edge = out.sensors[kSensorTempEdge].supported != 0;
        const bool fan = out.sensors[kSensorFanRpm].supported != 0;
        const bool asic = out.sensors[kSensorAsicPower].supported != 0;
        const bool gfx_power = out.sensors[kSensorGfxPower].supported != 0;
        if (st.dgpu_idx < 0 && (board || (edge && fan))) {
            st.dgpu_idx = idx;
            st.dgpu_has_board = board;
        } else if (st.igpu_idx < 0 && asic && gfx_power && !edge && !fan) {
            st.igpu_idx = idx;
        }
        if (st.dgpu_idx >= 0 && st.igpu_idx >= 0) break;
    }
    st.ok = (st.dgpu_idx >= 0 || st.igpu_idx >= 0);
    return st.ok;
}

int sensor_value(const AdlPMLogDataOutput& out, int id) {
    const auto& s = out.sensors[id];
    return (s.supported && s.value > 0) ? s.value : 0;
}

#endif  // _WIN32

}  // namespace

HwTelemetry read_hw_telemetry() {
    HwTelemetry t;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        const uint64_t total = static_cast<uint64_t>(ms.ullTotalPhys);
        const uint64_t avail = static_cast<uint64_t>(ms.ullAvailPhys);
        t.has_ram = true;
        t.ram_total_bytes = total;
        t.ram_used_bytes = total > avail ? (total - avail) : 0;
        t.ram_pct = total ? (100.0 * static_cast<double>(t.ram_used_bytes) / static_cast<double>(total)) : 0.0;
    }

    AdlState& st = adl_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!ensure_adl_locked(st)) return t;

    AdlPMLogDataOutput out{};
    if (st.dgpu_idx >= 0 && st.query(st.ctx, st.dgpu_idx, &out) == 0) {
        t.has_dgpu = true;
        t.dgpu_power_w = sensor_value(out, st.dgpu_has_board ? kSensorBoardPower : kSensorAsicPower);
        t.dgpu_temp_edge_c = sensor_value(out, kSensorTempEdge);
        t.dgpu_temp_mem_c = sensor_value(out, kSensorTempMem);
        t.dgpu_temp_hotspot_c = sensor_value(out, kSensorTempHotspot);
        t.dgpu_fan_rpm = sensor_value(out, kSensorFanRpm);
        t.dgpu_fan_pct = sensor_value(out, kSensorFanPct);
        t.dgpu_activity_pct = sensor_value(out, kSensorActivityGfx);
        t.dgpu_gfxclk_mhz = sensor_value(out, kSensorGfxClk);
        t.dgpu_memclk_mhz = sensor_value(out, kSensorMemClk);
    }
    if (st.igpu_idx >= 0 && st.query(st.ctx, st.igpu_idx, &out) == 0) {
        t.has_igpu = true;
        t.cpu_power_w = sensor_value(out, kSensorAsicPower);
        t.igpu_gfx_power_w = sensor_value(out, kSensorGfxPower);
        t.cpu_soc_power_w = sensor_value(out, kSensorSocPower);
        t.cpu_temp_c = sensor_value(out, kSensorTempGfx);
        t.cpu_soc_temp_c = sensor_value(out, kSensorTempSoc);
    }
#endif
    return t;
}

}  // namespace qwen4
