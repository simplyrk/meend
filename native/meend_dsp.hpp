#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

constexpr int MEEND_MAX_VOICES = 16;

struct MeendVoiceCmd {
    int32_t finger_id;        // <= 0 means empty slot
    int32_t active;           // 1 = finger down or sustained, 0 = releasing
    float freq_hz;            // continuous pitch in Hz
    float z;                  // continuous pressure [0..1]
    float y;                  // continuous timbre [0..1]
    float strike_vel;         // initial attack velocity [0..1]
    float pan;                // stereo pan [-1..+1]
    float slide_speed;        // normalized finger speed for friction/bow models
    int32_t trigger_seq;      // incremented on fresh finger touchdown
    int32_t preset_override;  // -1 = use global preset, else 0..7
};

struct MeendGlobalParams {
    int32_t preset;           // 0..7
    float master_volume;      // 0..1.5
    float brightness;         // 0..1
    float z_sensitivity;      // 0.3..2.5
    float attack_ms;          // 1..300
    float release_ms;         // 20..4000
    float reverb_wet;         // 0..0.9
    float reverb_size;        // 0.3..0.98
    float chorus_wet;         // 0..0.75
    float stereo_width;       // 0..1
    int32_t drone_enabled;    // 0 or 1
    float drone_hz;           // root drone Hz
    float drone_volume;       // 0..0.8
};

struct MeendEngine;

MeendEngine* meend_create(int32_t sample_rate);
void meend_destroy(MeendEngine* engine);
void meend_reset(MeendEngine* engine);

// Thread-safe (lock-free seqlock) snapshot push from control/trackpad thread.
void meend_push_state(
    MeendEngine* engine,
    const MeendVoiceCmd* voices,
    int32_t num_voices,
    const MeendGlobalParams* params
);

// Real-time audio render: writes n_frames * 2 interleaved float32 samples (L, R).
// Returns block RMS level.
float meend_render(
    MeendEngine* engine,
    float* out_stereo,
    int32_t n_frames
);

// Returns active audible voice count (including voices still in release tail).
int32_t meend_active_voice_count(MeendEngine* engine);

#ifdef __cplusplus
}
#endif
