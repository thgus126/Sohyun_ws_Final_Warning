from copy import deepcopy
import numpy as np
from occlusion.weather_effects import apply_weather

RAIN = {
    "haze_alpha": .1, "haze_colour_rgb": [150,160,170], "background_blur_sigma_px": .5,
    "streak_count": 30, "fall_speed_px_per_frame_range": [3.,8.],
    "streak_length_px_range": [5.,12.], "maximum_streak_thickness_px": 2,
    "slant_px_per_length": .2, "streak_blur_sigma_px": .5, "streak_opacity": .4,
    "streak_colour_rgb": [210,220,230], "window_droplet_count": 5,
    "droplet_radius_px_range": [2.,5.], "droplet_edge_sigma_px": 1.,
    "droplet_opacity": .3, "droplet_blur_sigma_px": 2.,
}
SNOW = {
    "haze_alpha": .12, "haze_colour_rgb": [220,225,230], "background_blur_sigma_px": .5,
    "flake_count": 35, "fall_speed_px_per_frame_range": [1.,4.],
    "flake_radius_px_range": [1.,4.], "horizontal_drift_px": 6., "drift_frequency": .1,
    "far_flake_blur_sigma_px": .7, "near_flake_blur_sigma_px": 1.2,
    "flake_opacity": .8, "flake_colour_rgb": [245,248,250],
}

def _image():
    x=np.linspace(0,255,96,dtype=np.uint8)
    return np.repeat(np.tile(x,(64,1))[...,None],3,axis=2)

def test_weather_deterministic_and_immutable():
    clean=_image(); original=clean.copy()
    a,ma,_=apply_weather(clean,"rain_heavy",sequence_seed=12,frame_index=8,config=RAIN)
    b,mb,_=apply_weather(clean,"rain_heavy",sequence_seed=12,frame_index=8,config=RAIN)
    assert np.array_equal(clean,original) and np.array_equal(a,b) and np.array_equal(ma,mb)
    assert a.dtype==np.uint8 and a.shape==clean.shape
    assert 0 <= float(ma.min()) <= float(ma.max()) <= 1

def test_weather_temporal_and_condition_difference():
    clean=_image()
    a,_,_=apply_weather(clean,"rain_heavy",sequence_seed=2,frame_index=1,config=deepcopy(RAIN))
    b,_,_=apply_weather(clean,"rain_heavy",sequence_seed=2,frame_index=2,config=deepcopy(RAIN))
    s,m,_=apply_weather(clean,"snow_heavy",sequence_seed=3,frame_index=1,config=SNOW)
    assert not np.array_equal(a,b) and not np.array_equal(a,s) and float(m.mean())>0


def test_surface_contamination_is_strong_fixed_and_deterministic():
    clean=_image()
    rain=deepcopy(RAIN)
    rain["surface_contamination"]={
        "enabled":True,"coverage":.60,"grid_hw":[5,7],"field_sigma_px":2.,
        "blob_count":6,"blob_radius_fraction_range":[.08,.22],"blob_weight":1.2,
        "blob_sigma_px":2.,"edge_bias":.1,"softness":.18,"opacity":.94,
        "distortion_px":3.,"distortion_grid_hw":[4,6],"distortion_sigma_px":2.,
        "blur_sigma_px":4.,"contrast":.42,"tint_fraction":.13,
        "tint_rgb":[177,190,199],"rim_highlight_opacity":.14,
    }
    snow=deepcopy(SNOW)
    snow["surface_contamination"]={
        "enabled":True,"coverage":.68,"grid_hw":[5,7],"field_sigma_px":2.,
        "blob_count":7,"blob_radius_fraction_range":[.08,.24],"blob_weight":1.4,
        "blob_sigma_px":2.,"edge_bias":.85,"softness":.16,"opacity":.96,
        "blur_sigma_px":4.,"texture_grid_hw":[5,7],"texture_sigma_px":2.,
        "snow_rgb":[235,240,243],"texture_amplitude":18.,"scene_fraction":.2,
    }
    rain_a,mask_a,meta_a=apply_weather(clean,"rain_heavy",sequence_seed=44,frame_index=3,config=rain)
    rain_b,mask_b,meta_b=apply_weather(clean,"rain_heavy",sequence_seed=44,frame_index=3,config=rain)
    snow_a,snow_mask,snow_meta=apply_weather(clean,"snow_heavy",sequence_seed=55,frame_index=3,config=snow)
    assert np.array_equal(rain_a,rain_b) and np.array_equal(mask_a,mask_b)
    assert meta_a==meta_b
    assert .45 < meta_a["surface_binary_coverage"] < .78
    assert .52 < snow_meta["surface_binary_coverage"] < .84
    assert float(mask_a.mean()) > .45 and float(snow_mask.mean()) > .50
    assert not np.array_equal(rain_a,snow_a)

