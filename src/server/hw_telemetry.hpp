// Hardware telemetry for the live dashboard (/stats): system RAM via
// GlobalMemoryStatusEx and AMD GPU/CPU power via ADL PMLog (atiadlxx.dll,
// loaded at runtime so the server still starts without the AMD driver DLL).
#pragma once

#include <cstdint>
#include <string>

namespace qwen4 {

struct HwTelemetry {
    // System RAM
    bool has_ram = false;
    uint64_t ram_total_bytes = 0;
    uint64_t ram_used_bytes = 0;
    double ram_pct = 0.0;

    // Discrete GPU (RX 9070 XT): ADL_PMLOG_BOARD_POWER (sensor 73, watts),
    // temperatures, fan and clocks.
    bool has_dgpu = false;
    int dgpu_power_w = 0;
    int dgpu_temp_edge_c = 0;
    int dgpu_temp_mem_c = 0;
    int dgpu_temp_hotspot_c = 0;
    int dgpu_fan_rpm = 0;
    int dgpu_fan_pct = 0;
    int dgpu_activity_pct = 0;
    int dgpu_gfxclk_mhz = 0;
    int dgpu_memclk_mhz = 0;

    // CPU package + integrated GPU (APU adapter's PMLog sensors).
    bool has_igpu = false;
    int cpu_power_w = 0;        // PMLOG_ASIC_POWER on the iGPU/APU adapter (CPU package)
    int igpu_gfx_power_w = 0;   // PMLOG_GFX_POWER
    int cpu_soc_power_w = 0;    // PMLOG_SOC_POWER
    int cpu_temp_c = 0;         // PMLOG_TEMPERATURE_GFX on the APU adapter
    int cpu_soc_temp_c = 0;     // PMLOG_TEMPERATURE_SOC
};

// Reads a single coherent snapshot. Cheap enough to call once per second.
HwTelemetry read_hw_telemetry();

}  // namespace qwen4
