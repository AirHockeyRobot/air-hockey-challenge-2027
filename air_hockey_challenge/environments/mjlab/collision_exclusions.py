"""Collision exclusions that depend on how the scene is attached in MJLab."""

from __future__ import annotations

import mujoco


def remap_floor_mallet_exclusions(spec: mujoco.MjSpec) -> None:
    """Keep the floor–mallet collision exclusion of the MJCF after fixed-base wrapping.

    The source MJCF excludes ``world`` against each mallet. MJLab attaches the
    fixed-base arena below ``air_hockey/mocap_base``; its floor is the only geom
    directly attached to that root. Rewrite only those exclusions after scene
    attachment so all other exclusions and explicit pairs retain their meaning.
    """
    floor = spec.geom("air_hockey/floor")
    mocap_root = spec.body("air_hockey/mocap_base")
    if floor is None or mocap_root is None or floor.parent.name == "world":
        return
    if floor.parent.name != mocap_root.name:
        raise ValueError(
            "air_hockey/floor is attached to an unexpected body: "
            f"{floor.parent.name!r} (expected {mocap_root.name!r})"
        )

    direct_geoms = [geom.name for geom in spec.geoms if geom.parent.name == mocap_root.name]
    if direct_geoms != [floor.name]:
        raise ValueError(
            "cannot safely remap world–mallet exclusions: expected floor to be "
            f"the only geom directly attached to {mocap_root.name!r}, got {direct_geoms}"
        )

    mallets = {
        body.name
        for body in spec.bodies
        if body.name.endswith("/striker_mallet")
        and body.name.startswith("air_hockey/iiwa_")
    }
    pending = {("world", mallet) for mallet in mallets}
    for exclusion in list(spec.excludes):
        pair = (exclusion.bodyname1, exclusion.bodyname2)
        reverse = (exclusion.bodyname2, exclusion.bodyname1)
        target = pair if pair in pending else reverse if reverse in pending else None
        if target is None:
            continue
        if target == pair:
            exclusion.bodyname1 = mocap_root.name
        else:
            exclusion.bodyname2 = mocap_root.name
        pending.remove(target)
    if pending:
        raise ValueError(f"missing world–mallet collision exclusions for {sorted(pending)}")
