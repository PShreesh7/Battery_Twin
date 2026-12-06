"""
Industrial Battery Digital Twin Physical Cell Visualization Component.
Renders an SVG/HTML technical schematic of a cylindrical 18650 Li-ion cell
tied directly to the selected cycle's capacity, state of health, and thermal telemetry.
"""


def render_battery_digital_twin_card(
    cell_id: str,
    soh_pct: float,
    current_cap: float,
    init_cap: float,
    voltage_mean: float,
    temp_mean: float,
    status_label: str,
    inspected_cycle: int = 1,
    total_cycles: int = 168,
    dataset_label: str = "NASA PCoE",
) -> str:
    """Render a technical, subtle 18650 digital-twin cell schematic and telemetry HUD."""
    if soh_pct >= 90.0:
        fill_color = "#23845B"
        status_bg = "#E8F5EE"
        status_text = "#1B6344"
        sei_status = "STABLE PASSIVATION"
        badge_symbol = "PASS"
        audience_note = (
            f"Cell {cell_id} retains {soh_pct:.1f}% of its nominal {init_cap:.2f} Ah capacity — "
            "operating comfortably within the healthy band above the 80% replacement threshold."
        )
    elif soh_pct >= 80.0:
        fill_color = "#B7791F"
        status_bg = "#FEF6E9"
        status_text = "#8C5A14"
        sei_status = "ACCELERATED SEI GROWTH"
        badge_symbol = "WARN"
        audience_note = (
            f"Cell {cell_id} is at {soh_pct:.1f}% SOH and approaching the 80% End-of-Life (EOL) threshold "
            f"({init_cap * 0.80:.3f} Ah). Plan preventive pack inspection."
        )
    else:
        fill_color = "#C63D4F"
        status_bg = "#FDECEE"
        status_text = "#932938"
        sei_status = "CRITICAL DEGRADATION"
        badge_symbol = "CRIT"
        audience_note = (
            f"Cell {cell_id} has crossed below the 80% EOL limit ({soh_pct:.1f}% SOH, {current_cap:.3f} Ah). "
            "Recommended for retirement or second-life reprioritization."
        )

    visual_fill = max(6.0, min(100.0, soh_pct))
    bar_width_px = int(220 * (visual_fill / 100.0))
    sei_thickness_px = max(2, min(14, int((100.0 - visual_fill) * 0.28)))
    cycle_progress_pct = min(100.0, max(0.0, (inspected_cycle / max(1, total_cycles)) * 100.0))

    # Thermal visual accent
    temp_status = "NOMINAL" if temp_mean < 30.0 else "ELEVATED" if temp_mean < 38.0 else "HIGH"
    temp_color = "#087F8C" if temp_mean < 30.0 else "#B7791F" if temp_mean < 38.0 else "#C63D4F"

    html = f"""
    <div class="twin-card">
        <div class="twin-card-header">
            <div>
                <div class="twin-eyebrow">
                    DIGITAL-TWIN CELL SCHEMATIC • CYCLE {inspected_cycle} OF {total_cycles} ({cycle_progress_pct:.0f}% LIFECYCLE)
                </div>
                <div class="twin-title">
                    {dataset_label} — Cell {cell_id} (LiCoO₂ / Graphite)
                </div>
            </div>
            <div style="display: flex; gap: 8px; align-items: center; flex-wrap: wrap;">
                <span style="
                    background: #F3F6F8;
                    color: {temp_color};
                    border: 1px solid #DCE4E9;
                    padding: 4px 10px;
                    border-radius: 6px;
                    font-family: 'JetBrains Mono', monospace;
                    font-size: 11px;
                    font-weight: 600;
                ">
                    THERMAL: {temp_mean:.1f}°C ({temp_status})
                </span>
                <span style="
                    background: {status_bg};
                    color: {status_text};
                    border: 1px solid {fill_color}40;
                    padding: 4px 12px;
                    border-radius: 6px;
                    font-family: 'JetBrains Mono', monospace;
                    font-size: 11px;
                    font-weight: 700;
                    letter-spacing: 0.04em;
                ">
                    [{badge_symbol}] {status_label}
                </span>
            </div>
        </div>

        <div class="twin-body">
            <!-- SVG Technical Battery Rendering -->
            <div class="twin-svg-wrap">
                <svg viewBox="0 0 308 130" width="100%" style="max-width: 320px;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="18650 Battery Digital Twin Schematic showing {soh_pct:.1f}% SOH">
                    <defs>
                        <linearGradient id="canisterGrad" x1="0%" y1="0%" x2="0%" y2="100%">
                            <stop offset="0%" stop-color="#EBF1F5" />
                            <stop offset="50%" stop-color="#FFFFFF" />
                            <stop offset="100%" stop-color="#DCE4E9" />
                        </linearGradient>
                        <linearGradient id="fillGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                            <stop offset="0%" stop-color="{fill_color}B8" />
                            <stop offset="100%" stop-color="{fill_color}" />
                        </linearGradient>
                    </defs>

                    <!-- Outer Steel Canister Body -->
                    <rect x="26" y="22" width="242" height="80" rx="8" fill="url(#canisterGrad)" stroke="#172B3A" stroke-width="2" />

                    <!-- Negative terminal base crimp -->
                    <rect x="19" y="34" width="7" height="56" rx="2" fill="#607180" stroke="#172B3A" stroke-width="1.5" />

                    <!-- Positive terminal button (+) -->
                    <rect x="268" y="44" width="14" height="36" rx="3" fill="#DCE4E9" stroke="#172B3A" stroke-width="2" />
                    <text x="275" y="66" font-family="'JetBrains Mono', monospace" font-size="12" font-weight="700" fill="#172B3A" text-anchor="middle">+</text>
                    <text x="11" y="66" font-family="'JetBrains Mono', monospace" font-size="12" font-weight="700" fill="#607180" text-anchor="middle">-</text>

                    <!-- Internal Capacity Track -->
                    <rect x="36" y="32" width="222" height="60" rx="4" fill="#F3F6F8" stroke="#DCE4E9" stroke-width="1" />

                    <!-- Active Capacity Fill Bar (smooth transition) -->
                    <rect x="36" y="32" width="{bar_width_px}" height="60" rx="4" fill="url(#fillGrad)" class="twin-svg-fill" />

                    <!-- Subtle SEI buildup band along bottom inner wall proportional to fade -->
                    <rect x="36" y="{92 - sei_thickness_px}" width="222" height="{sei_thickness_px}" rx="2" fill="#172B3A" fill-opacity="0.10" />

                    <!-- Segment Markers -->
                    <line x1="91" y1="32" x2="91" y2="92" stroke="#FFFFFF" stroke-opacity="0.35" stroke-width="1.5" stroke-dasharray="2 2" />
                    <line x1="146" y1="32" x2="146" y2="92" stroke="#FFFFFF" stroke-opacity="0.35" stroke-width="1.5" stroke-dasharray="2 2" />
                    <line x1="201" y1="32" x2="201" y2="92" stroke="#FFFFFF" stroke-opacity="0.35" stroke-width="1.5" stroke-dasharray="2 2" />

                    <!-- 80% EOL Threshold Line (36 + 0.8 * 220 = 212) -->
                    <line x1="212" y1="26" x2="212" y2="98" stroke="#C63D4F" stroke-width="2" stroke-dasharray="3 2" />
                    <text x="212" y="16" font-family="'JetBrains Mono', monospace" font-size="9" font-weight="700" fill="#C63D4F" text-anchor="middle">80% EOL</text>

                    <!-- Readout Pill Inside Cell -->
                    <rect x="96" y="47" width="102" height="30" rx="5" fill="#FFFFFF" fill-opacity="0.88" stroke="#DCE4E9" stroke-width="1" />
                    <text x="147" y="67" font-family="'JetBrains Mono', monospace" font-size="13" font-weight="700" fill="#172B3A" text-anchor="middle">
                        {soh_pct:.1f}% SOH
                    </text>

                    <!-- Dimension & Model Annotation -->
                    <text x="147" y="118" font-family="'JetBrains Mono', monospace" font-size="9" fill="#607180" text-anchor="middle">
                        CYLINDRICAL FORMAT • NOMINAL Q₀={init_cap:.2f} Ah • CELL {cell_id}
                    </text>
                </svg>
            </div>

            <!-- Real-Time Telemetry Readout Grid -->
            <div class="twin-metrics-grid">
                <div class="twin-subcard">
                    <div class="twin-sublabel">Terminal Voltage</div>
                    <div class="twin-subval">
                        {voltage_mean:.3f} <span class="twin-unit">V</span>
                    </div>
                    <div class="twin-subhint">Mean cycle discharge potential</div>
                </div>

                <div class="twin-subcard">
                    <div class="twin-sublabel">Cell Temperature</div>
                    <div class="twin-subval" style="color: {temp_color};">
                        {temp_mean:.1f} <span class="twin-unit">°C</span>
                    </div>
                    <div class="twin-subhint">Recorded cycle thermal mean</div>
                </div>

                <div class="twin-subcard">
                    <div class="twin-sublabel">Cycle Capacity</div>
                    <div class="twin-subval" style="color: #087F8C;">
                        {current_cap:.3f} <span class="twin-unit">Ah</span>
                    </div>
                    <div class="twin-subhint">80% EOL limit: {init_cap * 0.80:.3f} Ah</div>
                </div>

                <div class="twin-subcard">
                    <div class="twin-sublabel">Estimated Degradation State</div>
                    <div class="twin-subval" style="font-size: 13px; padding-top: 4px;">
                        {sei_status}
                    </div>
                    <div class="twin-subhint">Capacity fade: {max(0.0, init_cap - current_cap):.3f} Ah</div>
                </div>
            </div>
        </div>

        <div class="twin-audience-note">
            <strong>Plain-Language Summary:</strong> {audience_note}
        </div>
    </div>
    """
    # Strip leading indentation and blank lines so CommonMark (st.markdown) does not
    # treat nested HTML after blank lines as an indented <pre><code> block.
    return "\n".join(line.strip() for line in html.splitlines() if line.strip())
