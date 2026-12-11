def generate_early_warning(
    zone: str,
    rain_3h_mm: float,
    depth_cm: float,
    risk_level: str,
) -> str:
    if risk_level == "High":
        return (
            f"HIGH FLOOD ALERT - {zone}: {rain_3h_mm:.1f} mm rain expected in 0-3 hrs. "
            f"Projected inundation depth ~{depth_cm:.1f} cm. Avoid underpasses, lakeshore roads, "
            f"and low-lying basements; alert BBMP emergency teams."
        )
    if risk_level == "Medium":
        return (
            f"MEDIUM FLOOD ADVISORY - {zone}: {rain_3h_mm:.1f} mm rain expected in 0-3 hrs. "
            f"Possible waterlogging (~{depth_cm:.1f} cm). Plan alternate routes and monitor storm drains."
        )
    return (
        f"LOW RISK - {zone}: {rain_3h_mm:.1f} mm rain expected in 0-3 hrs. "
        f"Normal drainage capacity expected (~{depth_cm:.1f} cm)."
    )
