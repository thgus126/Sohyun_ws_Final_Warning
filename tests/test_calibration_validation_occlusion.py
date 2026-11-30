import numpy as np

from final_warning.calibration_validation import EdgeExtractionConfig
from final_warning.calibration_validation_occlusion import (
    extract_projected_static_structure_edges,
)


def test_back_surface_is_rejected_by_local_z_buffer():
    rows = []
    for depth in (10.0, 15.0):
        for x in np.linspace(-1.0, 1.0, 16):
            for y in np.linspace(-1.0, 1.0, 16):
                rows.append([x, y, depth, 10.0 + x])
    cloud = np.asarray(rows, dtype=np.float32)
    static_voxel = 0.10
    static_cells = np.unique(np.rint(cloud[:, :3] / static_voxel).astype(np.int64), axis=0)
    intrinsic = np.asarray([[100.0, 0.0, 100.0], [0.0, 100.0, 100.0], [0.0, 0.0, 1.0]])
    uv, depth, metadata = extract_projected_static_structure_edges(
        cloud,
        static_cells=static_cells,
        static_voxel_size_m=static_voxel,
        t_camera_from_os2=np.eye(4),
        intrinsic=intrinsic,
        image_size_wh=(200, 200),
        geometry_ranges=((-2.0, 2.0), (-2.0, 2.0), (1.0, 20.0)),
        config=EdgeExtractionConfig(
            voxel_size_m=0.10,
            neighbour_radius_m=0.40,
            image_margin_px=1,
            depth_discontinuity_m=0.75,
        ),
    )
    assert len(uv) > 0
    assert np.all(depth < 11.0)
    assert metadata["depth_discontinuity_rejected"] > 0
