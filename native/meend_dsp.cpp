#include "meend_dsp.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr int kDelaySize = 8192;   // 85 ms @ 96 kHz -> supports down to 12 Hz even in 96 kHz Hi-Res!
constexpr int kDelayMask = kDelaySize - 1;

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float smoothstep(float edge0, float edge1, float x) {
    float t = clampf((x - edge0) / std::max(1e-5f, edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float flush_denormal(float x) {
    return (std::fabs(x) < 1e-20f) ? 0.0f : x;
}

inline float polyblep(float t, float dt) {
    if (dt <= 0.0f) return 0.0f;
    if (t < dt) {
        float x = t / dt;
        return x + x - x * x - 1.0f;
    }
    if (t > 1.0f - dt) {
        float x = (t - 1.0f) / dt;
        return x * x + x + x + 1.0f;
    }
    return 0.0f;
}

inline float polyblep_saw(float phase, float dt) {
    float s = 2.0f * phase - 1.0f;
    return s - polyblep(phase, dt);
}

inline float wrap_phase(float p) {
    p -= std::floor(p);
    return p < 0.0f ? p + 1.0f : p;
}

inline float one_pole_coeff(float tau_s, float sr) {
    if (tau_s <= 1e-5f) return 1.0f;
    return 1.0f - std::exp(-1.0f / (tau_s * sr));
}

// Fast deterministic PRNG (xorshift32) — real-time safe, zero locks.
struct FastRng {
    uint32_t state = 0x12345678u;
    inline float next_bipolar() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x ? x : 0x9E3779B9u;
        return static_cast<float>(static_cast<int32_t>(state)) * (1.0f / 2147483648.0f);
    }
};

// Cytomic / Andrew Simper Zero-Delay Feedback State-Variable Filter.
struct ZdfSvf {
    float g = 0.1f;
    float k = 1.0f;
    float a1 = 1.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float ic1eq = 0.0f;
    float ic2eq = 0.0f;

    inline void reset() {
        ic1eq = 0.0f;
        ic2eq = 0.0f;
    }

    inline void set(float fc, float q, float sr) {
        fc = clampf(fc, 18.0f, 0.44f * sr);
        q = clampf(q, 0.45f, 22.0f);
        g = std::tan(kPi * fc / sr);
        k = 1.0f / q;
        a1 = 1.0f / (1.0f + g * (g + k));
        a2 = g * a1;
        a3 = g * a2;
    }

    inline void process(float v0, float& lp, float& bp, float& hp) {
        float v3 = v0 - ic2eq;
        float v1 = a1 * ic1eq + a2 * v3;
        float v2 = ic2eq + a2 * ic1eq + a3 * v3;
        ic1eq = flush_denormal(2.0f * v1 - ic1eq);
        ic2eq = flush_denormal(2.0f * v2 - ic2eq);
        lp = v2;
        bp = v1;
        hp = v0 - k * v1 - v2;
    }

    inline float process_lp(float v0) {
        float lp, bp, hp;
        process(v0, lp, bp, hp);
        return lp;
    }

    inline float process_bp(float v0) {
        float lp, bp, hp;
        process(v0, lp, bp, hp);
        return bp;
    }
};

// 4-point Catmull-Rom fractional delay line (4096 samples = 85 ms @ 48 kHz -> down to ~12 Hz).
struct FracDelay {
    float buf[kDelaySize]{};
    int wp = 0;

    inline void reset() {
        std::memset(buf, 0, sizeof(buf));
        wp = 0;
    }

    inline void write(float x) {
        buf[wp] = flush_denormal(x);
        wp = (wp + 1) & kDelayMask;
    }

    // Read sample delayed by `delay` samples before the NEXT write slot `wp`.
    inline float read(float delay) const {
        delay = clampf(delay, 2.0f, static_cast<float>(kDelaySize - 4));
        float rpos = static_cast<float>(wp) - delay;
        int i1 = static_cast<int>(std::floor(rpos));
        float frac = rpos - static_cast<float>(i1);
        int i0 = (i1 - 1) & kDelayMask;
        int i1m = i1 & kDelayMask;
        int i2 = (i1 + 1) & kDelayMask;
        int i3 = (i1 + 2) & kDelayMask;

        float y0 = buf[i0];
        float y1 = buf[i1m];
        float y2 = buf[i2];
        float y3 = buf[i3];

        // Catmull-Rom cubic interpolation
        float c0 = y1;
        float c1 = 0.5f * (y2 - y0);
        float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        return ((c3 * frac + c2) * frac + c1) * frac + c0;
    }
};

// Exact phase delay (in samples) of 1-pole lowpass y[n] = (1-a)*x[n] + a*y[n-1].
inline float onepole_phase_delay(float a, float freq_hz, float sr) {
    float w = kTwoPi * freq_hz / sr;
    if (w < 1e-4f) return a / std::max(1e-4f, 1.0f - a);
    float num = a * std::sin(w);
    float den = 1.0f - a * std::cos(w);
    return std::atan2(num, den) / w;
}

// 5-vowel human vocal tract formant table: OO, OH, AH, EH, EE
struct FormantPreset {
    float f[5];
    float q[5];
    float g[5];
};

constexpr FormantPreset kVowels[5] = {
    // OO (/u/)
    {{310.0f, 760.0f, 2320.0f, 3250.0f, 4450.0f}, {6.0f, 7.5f, 10.0f, 11.0f, 12.0f}, {1.05f, 0.52f, 0.16f, 0.10f, 0.05f}},
    // OH (/o/)
    {{460.0f, 890.0f, 2500.0f, 3350.0f, 4500.0f}, {6.2f, 8.0f, 10.5f, 11.5f, 12.0f}, {1.00f, 0.68f, 0.22f, 0.13f, 0.06f}},
    // AH (/a/)
    {{710.0f, 1160.0f, 2620.0f, 3480.0f, 4550.0f}, {6.8f, 8.5f, 11.0f, 12.0f, 12.0f}, {1.00f, 0.85f, 0.36f, 0.18f, 0.08f}},
    // EH (/e/)
    {{540.0f, 1840.0f, 2580.0f, 3550.0f, 4620.0f}, {6.5f, 9.5f, 11.5f, 12.0f, 12.0f}, {0.92f, 0.78f, 0.42f, 0.20f, 0.09f}},
    // EE (/i/)
    {{290.0f, 2260.0f, 3020.0f, 3720.0f, 4720.0f}, {6.2f, 10.5f, 12.0f, 12.5f, 13.0f}, {0.95f, 0.62f, 0.46f, 0.22f, 0.10f}},
};

// Glass Harmonica & Tibetan Singing Bowl 12-mode frequency ratios
constexpr float kGlassRatios[12] = {
    1.0000f, 1.0014f, 2.0000f, 2.0022f, 3.0000f, 4.0030f,
    5.0080f, 6.0120f, 2.7560f, 5.4040f, 8.9330f, 4.0700f
};
constexpr float kGlassWeightsLowY[12] = {
    1.00f, 0.42f, 0.34f, 0.16f, 0.15f, 0.08f,
    0.04f, 0.02f, 0.03f, 0.02f, 0.01f, 0.01f
};
constexpr float kGlassWeightsHighY[12] = {
    0.85f, 0.62f, 0.38f, 0.30f, 0.22f, 0.16f,
    0.12f, 0.09f, 0.48f, 0.32f, 0.18f, 0.24f
};
constexpr float kGlassDecays[12] = {
    3.2f, 3.0f, 2.4f, 2.2f, 1.7f, 1.3f,
    1.0f, 0.8f, 2.6f, 1.8f, 1.1f, 1.4f
};

// The preset a voice should be playing: its own override, or the instrument selected globally.
inline int target_preset_of(const MeendVoiceCmd& cmd, const MeendGlobalParams& gp) {
    return (cmd.preset_override >= 0 && cmd.preset_override < 8)
        ? cmd.preset_override
        : clampf(static_cast<float>(gp.preset), 0.0f, 7.0f);
}

// Smoothing and envelope coefficients shared by all voices. They depend only on the sample rate and the
// global parameters, which are fixed for one meend_render call, so they are computed once per call
// rather than once per voice per sample.
struct VoiceCoeffs {
    float a_freq;           // 2.4 ms pitch smoothing: no 100 Hz step artifacts, instant vibrato
    float a_y;
    float a_pan;
    float a_z_attack;       // fast expressive pressure attack...
    float a_z_release;      // ...and velvety release
    float a_env_attack;
    float burst_decay;      // 32 ms decay of the bow/lip attack accent
    float env_decay;        // release tail of most instruments
    float env_decay_glass;  // glass/bowl rings for at least 1.8 s
    float env_decay_sarod;  // sarod string rings for at least 1.1 s
    bool silence_holds;     // with these values a silent, unplayed voice stays exactly silent

    VoiceCoeffs(const MeendGlobalParams& gp, float sr) {
        a_freq = one_pole_coeff(0.0024f, sr);
        a_y = one_pole_coeff(0.011f, sr);
        a_pan = one_pole_coeff(0.018f, sr);
        const float attack_s = clampf(gp.attack_ms, 1.5f, 300.0f) * 0.001f;
        a_z_attack = one_pole_coeff(attack_s, sr);
        a_z_release = one_pole_coeff(std::max(0.012f, attack_s * 1.4f), sr);
        a_env_attack = one_pole_coeff(std::min(0.004f, attack_s), sr);
        burst_decay = std::exp(-1.0f / (0.032f * sr));
        const float rel_ms = clampf(gp.release_ms, 20.0f, 4500.0f);
        env_decay = release_decay(rel_ms, sr);
        env_decay_glass = release_decay(std::max(rel_ms, 1800.0f), sr);
        env_decay_sarod = release_decay(std::max(rel_ms, 1100.0f), sr);
        silence_holds = std::isfinite(a_z_release) && std::isfinite(env_decay)
            && std::isfinite(env_decay_glass) && std::isfinite(env_decay_sarod);
    }

    static float release_decay(float rel_ms, float sr) {
        return std::exp(-1.0f / (rel_ms * 0.001f * sr));
    }
};

struct VoiceState {
    int32_t last_trigger_seq = 0;
    int32_t preset_active = 0;

    // Smoothed controls
    float freq = 261.63f;
    float z = 0.0f;
    float y = 0.5f;
    float pan = 0.0f;
    float env = 0.0f;         // Release/gate envelope
    float attack_burst = 0.0f;
    float prev_z_target = 0.0f;
    float strike_vel = 0.5f;

    // Oscillators & phases
    float phase = 0.0f;
    float phase2 = 0.0f;
    float phase3 = 0.0f;
    float sub_phase = 0.0f;
    float drift_lp = 0.0f;
    float pad_phases_l[10]{};
    float pad_phases_r[10]{};

    // Waveguide & loop state (Cello, Flute, Sarod)
    FracDelay wg;
    float wg_lp = 0.0f;
    float wg_dc_x = 0.0f;
    float wg_dc_y = 0.0f;
    int pluck_samples_left = 0;
    float pluck_comb_buf[256]{};
    int pluck_comb_idx = 0;

    // Filters (Body resonators, Brass bell, Vocal 5-formant, Ladder)
    ZdfSvf svf[5];
    float dc_x = 0.0f;
    float dc_y = 0.0f;

    // Glass Harmonica / Bowl 12 coupled modal resonators
    float mr[12]{};
    float mi[12]{};
    float m_exc_phase[12]{};

    FastRng rng;
    int ctrl_decim = 0;
    bool audible = false;

    void init(uint32_t seed) {
        rng.state = seed ? seed : 0xA511E9B3u;
        reset_dsp();
    }

    void reset_dsp() {
        wg.reset();
        wg_lp = 0.0f;
        wg_dc_x = 0.0f;
        wg_dc_y = 0.0f;
        pluck_samples_left = 0;
        std::memset(pluck_comb_buf, 0, sizeof(pluck_comb_buf));
        pluck_comb_idx = 0;
        for (auto& f : svf) f.reset();
        dc_x = 0.0f;
        dc_y = 0.0f;
        std::memset(mr, 0, sizeof(mr));
        std::memset(mi, 0, sizeof(mi));
        std::memset(m_exc_phase, 0, sizeof(m_exc_phase));
        std::memset(pad_phases_l, 0, sizeof(pad_phases_l));
        std::memset(pad_phases_r, 0, sizeof(pad_phases_r));
        phase = 0.0f;
        phase2 = 0.0f;
        phase3 = 0.0f;
        sub_phase = 0.0f;
        drift_lp = 0.0f;
        ctrl_decim = 0;
    }

    void on_new_touch(const MeendVoiceCmd& cmd, int preset, float sr) {
        last_trigger_seq = cmd.trigger_seq;
        preset_active = preset;
        freq = clampf(cmd.freq_hz, 16.0f, 9600.0f);
        y = clampf(cmd.y, 0.0f, 1.0f);
        pan = clampf(cmd.pan, -1.0f, 1.0f);
        strike_vel = clampf(cmd.strike_vel, 0.12f, 1.0f);
        attack_burst = 0.35f + 0.65f * strike_vel;
        prev_z_target = cmd.z;
        ctrl_decim = 0;

        // If voice was silent, reset resonators cleanly; if re-triggered, preserve smooth tail for glass/sarod
        if (env < 0.004f) {
            reset_dsp();
            z = 0.0f;
        }
        // For Sarod/Harp, launch a fresh Karplus-Strong pluck burst proportional to pitch period!
        if (preset == 5) {
            int period_samps = static_cast<int>(clampf(sr / std::max(30.0f, freq), 20.0f, 760.0f));
            pluck_samples_left = std::max(48, std::min(640, period_samps));
            std::memset(pluck_comb_buf, 0, sizeof(pluck_comb_buf));
            pluck_comb_idx = 0;
        }
    }

    inline float dc_block(float x) {
        float y_out = x - dc_x + 0.9972f * dc_y;
        dc_x = x;
        dc_y = flush_denormal(y_out);
        return y_out;
    }

    // A voice nobody is playing, with nothing left to ring, renders exact zeros. All render_sample does
    // for it is follow the preset and let the attack accent decay, so step_silent does that for a whole
    // call at once. The two must stay in step: step_silent(n) leaves the voice exactly as n calls of
    // render_sample would.
    inline bool is_silent(const MeendVoiceCmd& cmd) const {
        return cmd.active == 0 && env == 0.0f && z == 0.0f && prev_z_target == 0.0f;
    }

    void step_silent(int target_preset, float burst_decay, int n_samples) {
        preset_active = target_preset;
        for (int n = 0; n < n_samples; ++n) {
            const float next = std::max(attack_burst * burst_decay, 0.0f);
            if (next == attack_burst) break;  // reached 0, or the smallest value the decay cannot shrink
            attack_burst = next;
        }
        env = 0.0f;
        z = 0.0f;
        prev_z_target = 0.0f;
        audible = false;
    }

    // Render 1 sample of this voice into (out_l, out_r)
    void render_sample(
        const MeendVoiceCmd& cmd,
        const MeendGlobalParams& gp,
        const VoiceCoeffs& kc,
        float sr,
        float& out_l,
        float& out_r
    ) {
        const int target_preset = target_preset_of(cmd, gp);

        if (cmd.finger_id > 0 && cmd.trigger_seq != last_trigger_seq && cmd.active) {
            on_new_touch(cmd, target_preset, sr);
        }

        // Handle smooth preset switching while idle
        if (!cmd.active && env < 0.0005f) {
            preset_active = target_preset;
        } else if (cmd.active && preset_active != target_preset) {
            // Instant live preset switch while holding finger: reset filter states cleanly
            preset_active = target_preset;
            for (auto& f : svf) f.reset();
            wg.reset();
            if (preset_active == 5) {
                pluck_samples_left = static_cast<int>(clampf(sr / std::max(40.0f, freq), 48.0f, 260.0f));
            }
        }

        const bool is_active = (cmd.finger_id > 0) && (cmd.active != 0);
        const float target_freq = clampf(cmd.freq_hz, 16.0f, 9600.0f);
        const float target_y = clampf(cmd.y, 0.0f, 1.0f);
        const float target_pan = clampf(cmd.pan, -1.0f, 1.0f);
        const float target_z = is_active ? clampf(cmd.z * gp.z_sensitivity, 0.0f, 1.25f) : 0.0f;

        // Smooth frequency, timbre and pan towards the finger
        if (is_active) {
            freq += kc.a_freq * (target_freq - freq);
            y += kc.a_y * (target_y - y);
            pan += kc.a_pan * (target_pan - pan);
        }

        // Asymmetric Z smoothing (fast expressive attack, velvety release)
        z += ((target_z > z) ? kc.a_z_attack : kc.a_z_release) * (target_z - z);

        // Detect rapid pressure swells for bow/lip transient accent
        float dz = std::max(0.0f, target_z - prev_z_target);
        prev_z_target = target_z;
        attack_burst = std::max(attack_burst * kc.burst_decay, dz * 2.2f);

        // Voice envelope / release tail (glass/bowl and sarod string ring naturally)
        if (is_active) {
            env += kc.a_env_attack * (1.0f - env);
        } else {
            env *= (preset_active == 4) ? kc.env_decay_glass
                : ((preset_active == 5) ? kc.env_decay_sarod : kc.env_decay);
        }

        if (env < 0.00025f && z < 0.00025f && !is_active) {
            env = 0.0f;
            z = 0.0f;
            audible = false;
            out_l = 0.0f;
            out_r = 0.0f;
            return;
        }
        audible = true;

        const float z_eff = clampf(z, 0.0f, 1.0f);
        const float z_over = clampf(z, 0.0f, 1.25f);
        const float bright = clampf(gp.brightness, 0.05f, 1.0f);
        const float slide = clampf(cmd.slide_speed, 0.0f, 3.0f);
        const float dt = freq / sr;

        // Update filter coefficients every 4 samples (12 kHz control rate -> zero zipper, 4x faster!)
        bool update_ctrl = (ctrl_decim == 0);
        ctrl_decim = (ctrl_decim + 1) & 3;

        float sig_l = 0.0f;
        float sig_r = 0.0f;
        float mono = 0.0f;
        bool is_stereo_voice = false;

        switch (preset_active) {
        case 0: {
            // =================================================================
            // 0: BOWED CELLO / VIOLIN
            // Helmholtz bow-position saw pair + sympathetic waveguide + 4-mode wooden body
            // =================================================================
            // Subtle organic bow micro-instability
            drift_lp += 0.0018f * (rng.next_bipolar() - drift_lp);
            float f_inst = freq * (1.0f + 0.0012f * drift_lp);
            float dt_inst = f_inst / sr;
            phase = wrap_phase(phase + dt_inst);

            // Bow position beta along string: Y=0 sul tasto (warm, beta~0.34), Y=1 sul ponticello (bright, beta~0.09)
            float beta = 0.34f - 0.25f * y;
            float p_shift = wrap_phase(phase + beta);
            // Exact Helmholtz bowed string harmonic profile: sin(k*pi*beta)/k
            float helmholtz = 0.50f * (polyblep_saw(phase, dt_inst) - polyblep_saw(p_shift, dt_inst));
            // Subtle stick-slip bow-hair micro-texture (living rosin feel without harsh fuzz)
            float bow_mod = 1.0f + 0.045f * drift_lp;
            float fund = std::sin(kTwoPi * phase);
            float drive = 0.52f + 0.92f * z_eff * (0.72f + 0.36f * y);
            float bowed = std::tanh(drive * bow_mod * (helmholtz + 0.34f * (1.0f - 0.42f * y) * fund));

            // Rosin bow-hair friction noise (delicate silkiness in flautando & fast bow attacks)
            float rosin_raw = rng.next_bipolar();
            if (update_ctrl) {
                svf[0].set(2300.0f + 1600.0f * y, 1.9f, sr);
                // Smoothly morph between Cello body (low notes) and Violin body (high notes)
                float v_mix = smoothstep(200.0f, 380.0f, freq);
                svf[1].set(lerpf(104.0f, 278.0f, v_mix), 3.8f, sr);  // A0 air cavity
                svf[2].set(lerpf(215.0f, 465.0f, v_mix), 4.2f, sr);  // B1- main wood
                svf[3].set(lerpf(370.0f, 545.0f, v_mix), 4.5f, sr);  // B1+ top plate
                // Silky wooden bow brightness lowpass (flautando -> warm concert forte)
                float lp_cut = freq * (1.4f + 6.8f * std::pow(z_eff, 0.90f)) * (0.45f + 0.90f * bright);
                lp_cut *= (0.68f + 0.62f * y);
                svf[4].set(clampf(lp_cut, 210.0f, 6800.0f), 0.72f, sr);
            }
            float rosin = svf[0].process_bp(rosin_raw) * (0.032f + 0.065f * (1.0f - z_eff) + 0.095f * attack_burst);

            // Couple into sympathetic fractional-delay string waveguide for organic glissando resonance
            float lp_a = 0.34f - 0.14f * y;
            float d_comp = onepole_phase_delay(lp_a, f_inst, sr);
            float delay_samps = sr / f_inst - d_comp;
            float wg_out = wg.read(delay_samps);
            wg_lp = (1.0f - lp_a) * wg_out + lp_a * wg_lp;
            float fb = is_active ? (0.48f + 0.18f * z_eff) : 0.78f;
            float exc = (bowed + rosin) * (is_active ? (0.10f + 0.90f * std::pow(z_eff, 0.85f)) : 0.0f);
            wg.write(std::tanh(exc * 0.58f + wg_lp * fb));

            float string_sig = 0.52f * exc + 0.52f * wg_lp;
            float dark_string = svf[4].process_lp(string_sig);

            // 4-mode wooden body resonance (A0 + B1- + B1+ + warm direct radiation)
            float b_a0 = svf[1].process_bp(dark_string) * 0.68f;
            float b_1m = svf[2].process_bp(dark_string) * 0.54f;
            float b_1p = svf[3].process_bp(dark_string) * 0.42f;
            mono = (0.48f * dark_string + 0.62f * (b_a0 + b_1m + b_1p)) * env * 0.74f;
            break;
        }

        case 1: {
            // =================================================================
            // 1: MODAL BRASS / FRENCH HORN (Nonlinear Lip-Reed + Flare)
            // =================================================================
            phase = wrap_phase(phase + dt);
            float w = kTwoPi * phase;
            float s1 = std::sin(w);

            // Acoustic brass shock-wave steepening (Bessel flare driven by Z pressure!)
            float flare = (0.10f + 1.18f * std::pow(z_over, 1.35f)) * (0.55f + 0.80f * bright);
            flare *= (0.64f + 0.68f * y);
            float reed = std::sin(w + flare * s1) + 0.22f * z_eff * std::sin(2.0f * w + 0.45f * flare * s1);
            // Warm orchestral horn compression (rich 2nd harmonic without harsh buzz)
            reed = std::tanh(reed * (0.78f + 0.55f * z_eff)) - 0.04f * z_eff * (reed * reed);

            // Lip buzz attack puff
            float puff = rng.next_bipolar() * attack_burst * 0.10f;

            if (update_ctrl) {
                // Dynamic horn-to-trumpet bell cutoff
                float fc = freq * (1.20f + 6.8f * std::pow(z_over, 1.25f)) * (0.45f + 0.92f * bright);
                fc *= (0.62f + 0.80f * y);
                svf[0].set(clampf(fc, 180.0f, 7500.0f), 0.85f + 0.45f * y, sr);
                // 3 Brass bell formants (horn warmth -> cup mute -> trumpet flare)
                svf[1].set(360.0f + 160.0f * y, 2.6f, sr);
                svf[2].set(840.0f + 480.0f * y, 3.2f, sr);
                svf[3].set(1850.0f + 1000.0f * y, 3.6f, sr);
            }
            float raw = (reed + puff) * (0.04f + 0.96f * std::pow(z_eff, 0.95f));
            float lp = svf[0].process_lp(raw);
            float f1 = svf[1].process_bp(lp) * (0.68f - 0.22f * y);
            float f2 = svf[2].process_bp(lp) * (0.38f + 0.22f * y);
            float f3 = svf[3].process_bp(lp) * (0.10f + 0.34f * y * z_eff);
            mono = dc_block(0.56f * lp + 0.56f * (f1 + f2 + f3)) * env * 0.70f;
            break;
        }

        case 2: {
            // =================================================================
            // 2: BAMBOO BANSURI / AIR-JET FLUTE (with Physical Octave Overblow!)
            // =================================================================
            drift_lp += 0.0022f * (rng.next_bipolar() - drift_lp);
            // Slight realistic breath pitch rise at firm Z
            float f_flute = freq * (1.0f + 0.0018f * drift_lp + 0.0035f * (z_eff - 0.5f));
            float dt_f = f_flute / sr;
            phase = wrap_phase(phase + dt_f);
            phase2 = wrap_phase(phase2 + 2.0f * dt_f);

            // Physical octave overblow when pressing firmly into Z (threshold modulated by Y)
            float ob_start = 0.84f - 0.10f * y;
            float overblow = smoothstep(ob_start, ob_start + 0.22f, z_over);

            // Air-jet cubic nonlinearity on warm sine fundamental + bamboo bore harmonics
            float f1 = std::sin(kTwoPi * phase);
            float f2 = std::sin(kTwoPi * phase2);
            float jet_in = f1 * (1.0f - 0.68f * overblow) + f2 * (0.18f + 0.88f * overblow);
            // Soft Cook jet nonlinearity x - 0.28*x^3
            float jet = jet_in - 0.26f * jet_in * jet_in * jet_in;
            // Subtle 3rd harmonic woody edge
            jet += 0.09f * z_eff * std::sin(3.0f * kTwoPi * phase) * (1.0f - 0.4f * overblow);

            // Breath turbulence tuned to bore air column + high embouchure chiff. While a note is held the
            // breath stays far under the tone (about 36 dB at mid Y, 27 dB at the top of the axis): it is
            // steady noise, which the ear hears as hiss beside the note rather than as part of it.
            float n = rng.next_bipolar();
            const float breath = y * y;  // breath comes in towards the top of the Y axis
            if (update_ctrl) {
                svf[0].set(clampf(f_flute * (1.85f + 1.15f * overblow), 220.0f, 8000.0f), 3.2f, sr);
                svf[1].set(2800.0f + 2400.0f * y, 1.4f, sr);
                svf[2].set(clampf(f_flute * (3.2f + 4.5f * bright + 2.0f * y), 600.0f, 11000.0f), 0.75f, sr);
            }
            float bore_air = svf[0].process_bp(n) * (0.035f + 0.20f * breath);
            float chiff = svf[1].process_bp(n) * (0.007f + 0.05f * breath + 0.24f * attack_burst);

            // Gentle bore waveguide for authentic hollow bamboo resonance
            float lp_a = 0.22f;
            float delay_samps = sr / std::max(50.0f, f_flute) - onepole_phase_delay(lp_a, f_flute, sr);
            float wg_r = wg.read(delay_samps);
            wg_lp = (1.0f - lp_a) * wg_r + lp_a * wg_lp;
            float breath_amp = is_active ? std::pow(z_eff, 0.78f) : 0.0f;
            float drive_in = (jet + bore_air * (0.35f + 0.65f * (1.0f - z_eff))) * breath_amp;
            wg.write(std::tanh(drive_in * 0.55f + wg_lp * 0.44f));

            float flute = svf[2].process_lp(0.68f * drive_in + 0.36f * wg_lp) + chiff * breath_amp;
            mono = dc_block(flute) * env * 0.74f;
            break;
        }

        case 3: {
            // =================================================================
            // 3: FORMANT CHOIR (Glottal Pulse + 5-Formant Continuous Vowel Morph)
            // Y morphs smoothly across OO -> OH -> AH -> EH -> EE
            // =================================================================
            // Gentle natural vocal micro-vibrato that blooms when sustaining at medium-high Z
            drift_lp += 0.0020f * (rng.next_bipolar() - drift_lp);
            phase3 = wrap_phase(phase3 + 5.2f / sr);
            float auto_vib = 0.0022f * z_eff * std::sin(kTwoPi * phase3);
            float f_vox = freq * (1.0f + auto_vib + 0.0014f * drift_lp);
            float dt_v = f_vox / sr;
            phase = wrap_phase(phase + dt_v);

            // Rosenberg / LF-inspired glottal pulse with Z-controlled open quotient
            float oq = clampf(0.76f - 0.36f * z_eff, 0.34f, 0.78f);
            float glottal = 0.0f;
            if (phase < oq) {
                float u = phase / oq;
                if (u < 0.72f) {
                    glottal = 0.5f * (1.0f - std::cos(kPi * u / 0.72f));
                } else {
                    glottal = std::cos(0.5f * kPi * (u - 0.72f) / 0.28f);
                }
            }
            // Smooth human glottal pulse with subtle dual-voice choral ensemble warmth
            phase2 = wrap_phase(phase2 + dt_v * 1.0032f);
            float glot_bright = 0.82f * (glottal - 0.35f)
                + 0.14f * polyblep_saw(phase, dt_v) * (0.30f + 0.70f * z_eff)
                + 0.24f * std::sin(kTwoPi * phase2);
            // Breathy aspiration noise strongest when Z is soft
            float aspiration = rng.next_bipolar() * (0.032f + 0.11f * (1.0f - 0.65f * z_eff));
            float src = dc_block(glot_bright + aspiration) * (0.05f + 0.95f * std::pow(z_eff, 0.85f));

            // Interpolate 5 vocal formants continuously across Y in [0..1] -> vowel index [0..4]
            float vy = clampf(y * 4.0f, 0.0f, 3.9999f);
            int v0 = static_cast<int>(vy);
            int v1 = std::min(4, v0 + 1);
            float vt = vy - static_cast<float>(v0);

            // Subtle soprano-vs-bass vocal tract length scaling with brightness
            float tract_scale = 0.88f + 0.26f * bright;
            float gains[5];
            for (int m = 0; m < 5; ++m) {
                gains[m] = lerpf(kVowels[v0].g[m], kVowels[v1].g[m], vt);
                if (update_ctrl) {
                    float fm = lerpf(kVowels[v0].f[m], kVowels[v1].f[m], vt) * tract_scale;
                    float qm = lerpf(kVowels[v0].q[m], kVowels[v1].q[m], vt);
                    svf[m].set(fm, qm, sr);
                }
            }
            float formants = 0.0f;
            for (int m = 0; m < 5; ++m) {
                // Higher formants bloom more with Z (operatic singing formant!)
                float z_boost = (m >= 2) ? (0.45f + 0.75f * z_eff) : 1.0f;
                formants += svf[m].process_bp(src) * gains[m] * z_boost;
            }
            // Add touch of warm chest fundamental so bass notes stay rich
            float chest = std::sin(kTwoPi * phase) * 0.22f * z_eff;
            mono = (formants * 1.05f + chest) * env * 0.78f;
            break;
        }

        case 4: {
            // =================================================================
            // 4: BOWED GLASS HARMONICA & TIBETAN SINGING BOWL (12 Coupled Modes)
            // Unconditionally stable complex modal resonators with long shimmer tail
            // =================================================================
            float friction = is_active ? std::pow(z_eff, 0.90f) * (0.72f + 0.55f * slide) : 0.0f;
            float sum_l = 0.0f;
            float sum_r = 0.0f;

            for (int m = 0; m < 12; ++m) {
                float fm = freq * kGlassRatios[m];
                if (fm >= 0.43f * sr) {
                    mr[m] *= 0.98f;
                    mi[m] *= 0.98f;
                    continue;
                }
                float w = kTwoPi * fm / sr;
                float c = std::cos(w);
                float s = std::sin(w);
                float tau = kGlassDecays[m] * (0.55f + 0.95f * bright);
                // Faster damping slightly if mode is high
                float r = std::exp(-1.0f / (tau * sr));

                float weight = lerpf(kGlassWeightsLowY[m], kGlassWeightsHighY[m], y);
                // Analytic complex friction drive excites the positive-frequency modal pole cleanly
                m_exc_phase[m] = wrap_phase(m_exc_phase[m] + fm / sr);
                float drive_scale = (1.0f - r) * weight * friction * 3.1f;
                float drive_r = drive_scale * (std::cos(kTwoPi * m_exc_phase[m]) + 0.12f * attack_burst * rng.next_bipolar());
                float drive_i = drive_scale * std::sin(kTwoPi * m_exc_phase[m]);

                float nr = r * (c * mr[m] - s * mi[m]) + drive_r;
                float ni = r * (s * mr[m] + c * mi[m]) + drive_i;
                mr[m] = flush_denormal(nr);
                mi[m] = flush_denormal(ni);

                // Alternate modes slightly left/right for shimmering stereo crystal field
                float side = (m & 1) ? 0.62f : 0.38f;
                sum_l += mr[m] * side;
                sum_r += mr[m] * (1.0f - side);
            }
            is_stereo_voice = true;
            // Pure linear Venetian crystal & singing bowl clarity (no harsh distortion on polyphonic chords)
            sig_l = sum_l * (0.15f + 0.85f * env) * 0.44f;
            sig_r = sum_r * (0.15f + 0.85f * env) * 0.44f;
            break;
        }

        case 5: {
            // =================================================================
            // 5: FRETLESS SAROD / PLUCKED WAVEGUIDE STRING
            // Karplus-Strong fractional delay with post-pluck slides, jawari buzz & e-bow Z
            // =================================================================
            float lp_a = clampf(0.46f - 0.32f * bright - 0.14f * y, 0.06f, 0.55f);
            float d_comp = onepole_phase_delay(lp_a, freq, sr);
            float delay_samps = sr / freq - d_comp;

            // Pluck burst excitation on fresh finger touchdown (warm filtered coconut-shell/plectrum transient)
            float exc = 0.0f;
            if (pluck_samples_left > 0) {
                --pluck_samples_left;
                float raw_n = rng.next_bipolar();
                drift_lp += 0.28f * (raw_n - drift_lp);  // Warm lowpassed pick burst
                // Pluck-position comb filter controlled by Y (neck -> bridge)
                int comb_d = static_cast<int>(clampf((0.08f + 0.38f * (1.0f - y)) * (sr / std::max(80.0f, freq)), 2.0f, 248.0f));
                pluck_comb_buf[pluck_comb_idx] = drift_lp;
                float delayed_n = pluck_comb_buf[(pluck_comb_idx - comb_d) & 255];
                pluck_comb_idx = (pluck_comb_idx + 1) & 255;
                float pluck_wave = (drift_lp - 0.78f * delayed_n);
                exc = pluck_wave * (1.10f + 1.35f * strike_vel);
            }

            // Continuous gentle e-bow / sympathetic sustain when pressing firmly with Z
            phase = wrap_phase(phase + dt);
            float ebow = is_active ? (0.026f * std::pow(z_eff, 1.4f) * std::sin(kTwoPi * phase)) : 0.0f;

            float wg_r = wg.read(delay_samps);
            wg_lp = (1.0f - lp_a) * wg_r + lp_a * wg_lp;
            // Subtle Indian Sarod/Sitar jawari curved-bridge harmonic bloom controlled by Y
            float jawari_amt = 0.045f * y * (0.4f + 0.6f * z_eff);
            float wg_jawari = wg_lp + jawari_amt * wg_lp * std::fabs(wg_lp);

            // Pitch-compensated string decay (longer sustain on bass strings, natural release)
            float decay_tau = is_active ? (2.2f + 2.8f * z_eff) : (clampf(gp.release_ms, 80.0f, 3500.0f) * 0.001f);
            float per_cycle_decay = std::exp(-1.0f / std::max(0.05f, decay_tau * freq));
            per_cycle_decay = clampf(per_cycle_decay, 0.88f, 0.9992f);

            float next_val = std::tanh(exc + ebow + wg_jawari * per_cycle_decay);
            wg.write(next_val);

            // Warm wooden sarod / metal-fingerboard resonant body
            if (update_ctrl) {
                svf[0].set(185.0f, 3.2f, sr);
                svf[1].set(520.0f + 240.0f * y, 3.5f, sr);
                svf[2].set(clampf(1800.0f + 6500.0f * bright * (0.5f + 0.5f * y), 900.0f, 11000.0f), 0.75f, sr);
            }
            float str_clean = svf[2].process_lp(dc_block(wg_lp));
            float body = svf[0].process_bp(str_clean) * 0.35f + svf[1].process_bp(str_clean) * 0.28f;
            mono = (0.72f * str_clean + 0.44f * body) * (0.12f + 0.88f * env) * 0.82f;
            break;
        }

        case 6: {
            // =================================================================
            // 6: WAVEFOLD FM + TRIGONOMETRIC FOLDER + 4-POLE ZDF LADDER
            // =================================================================
            // Smoothly crossfade integer harmonic FM ratios across Y (1:1 -> 2:1 -> 3:1 -> 4:1)
            float ry = clampf(y * 3.0f, 0.0f, 2.9999f);
            int r0 = 1 + static_cast<int>(ry);
            int r1 = r0 + 1;
            float rt = ry - std::floor(ry);

            phase = wrap_phase(phase + dt);
            phase2 = wrap_phase(phase2 + dt * static_cast<float>(r0));
            phase3 = wrap_phase(phase3 + dt * static_cast<float>(r1));
            sub_phase = wrap_phase(sub_phase + 0.5f * dt);

            float mod = lerpf(std::sin(kTwoPi * phase2), std::sin(kTwoPi * phase3), rt);
            float fm_idx = (0.20f + 3.2f * std::pow(z_eff, 1.15f)) * (0.45f + 0.85f * bright);
            float carrier = std::sin(kTwoPi * phase + fm_idx * mod);
            float sub = std::sin(kTwoPi * sub_phase) * 0.24f * (1.0f - 0.35f * y);

            // Trigonometric wavefolder driven by Z * Y
            float fold_gain = 1.0f + 1.95f * z_eff * (0.35f + 0.65f * y);
            float folded = std::sin(fold_gain * (carrier * 0.85f)) * 0.78f + sub;

            // Cascaded 2x2-pole (4-pole) ZDF resonant ladder lowpass
            if (update_ctrl) {
                float fc = freq * (1.3f + 11.0f * std::pow(z_over, 1.25f)) * (0.45f + 1.05f * bright);
                float q = 0.85f + 2.2f * y * z_eff;
                svf[0].set(clampf(fc, 120.0f, 13000.0f), q, sr);
                svf[1].set(clampf(fc * 1.12f, 140.0f, 14000.0f), 0.8f + 0.8f * y, sr);
            }
            float f_out = svf[1].process_lp(svf[0].process_lp(folded));
            mono = f_out * (0.04f + 0.96f * std::pow(z_eff, 0.88f)) * env * 0.66f;
            break;
        }

        case 7:
        default: {
            // =================================================================
            // 7: CELESTIAL PAD (10-Partial Stereo Additive Spectral Morph)
            // =================================================================
            float sum_l = 0.0f;
            float sum_r = 0.0f;
            const float nyq = 0.44f * sr;

            for (int k = 1; k <= 10; ++k) {
                float fk = freq * static_cast<float>(k);
                if (fk >= nyq) continue;
                // Gentle stereo ensemble detuning spreads partials smoothly across L/R
                float det = 0.0018f + 0.00035f * static_cast<float>(k);
                pad_phases_l[k - 1] = wrap_phase(pad_phases_l[k - 1] + (fk * (1.0f - det)) / sr);
                pad_phases_r[k - 1] = wrap_phase(pad_phases_r[k - 1] + (fk * (1.0f + det)) / sr);

                // Y morphs: low Y = hollow warm organ/fifths; mid Y = lush strings; high Y = crystal halo
                float organ_w = (k == 1) ? 1.0f : ((k == 2) ? 0.35f : ((k == 3) ? 0.52f : ((k == 5) ? 0.24f : 0.04f)));
                float string_w = 1.0f / std::pow(static_cast<float>(k), 0.92f);
                float halo_w = (k == 1) ? 0.72f : ((k == 2 || k == 4 || k == 6 || k == 8) ? (0.62f / std::sqrt(static_cast<float>(k))) : (0.28f / static_cast<float>(k)));

                float w_spec = (y < 0.5f)
                    ? lerpf(organ_w, string_w, y * 2.0f)
                    : lerpf(string_w, halo_w, (y - 0.5f) * 2.0f);

                // Z blooms upper harmonics continuously!
                float z_tilt = std::pow(clampf(0.06f + 0.94f * z_eff, 0.01f, 1.0f), 0.65f + 0.22f * static_cast<float>(k - 1));
                float b_tilt = std::pow(clampf(bright, 0.12f, 1.0f), 0.18f * static_cast<float>(k - 1));
                float amp = w_spec * z_tilt * b_tilt;

                sum_l += std::sin(kTwoPi * pad_phases_l[k - 1]) * amp;
                sum_r += std::sin(kTwoPi * pad_phases_r[k - 1]) * amp;
            }
            is_stereo_voice = true;
            sig_l = sum_l * 0.38f * env;
            sig_r = sum_r * 0.38f * env;
            break;
        }
        }

        // Equal-power stereo panning from finger X position across trackpad
        float p_eff = clampf(pan * gp.stereo_width, -0.88f, 0.88f);
        float angle = (p_eff + 1.0f) * 0.25f * kPi;
        float gl = std::cos(angle);
        float gr = std::sin(angle);

        if (is_stereo_voice) {
            out_l = (sig_l * gl + sig_r * (0.35f * gl));
            out_r = (sig_r * gr + sig_l * (0.35f * gr));
        } else {
            out_l = mono * gl;
            out_r = mono * gr;
        }
    }
};

// sin(x) for the tanpura's oscillators, evaluated in double precision with plain arithmetic so that a
// loop of them compiles to vector code. For every phase an oscillator can have, the result is the
// double-precision sine rounded to float. libm's sinf, which this replaces here, is one unit in the
// last place away from that for 1.3% of them.
inline float sin_precise(float x) {
    constexpr double kInvPi = 0.31830988618379067154;
    constexpr double kPiHi = 3.141592653589793116;    // nearest double to pi
    constexpr double kPiLo = 1.2246467991473532e-16;  // pi - kPiHi
    const double t = static_cast<double>(x);
    const double k = std::nearbyint(t * kInvPi);      // x = k*pi + r with |r| <= pi/2
    const double r = (t - k * kPiHi) - k * kPiLo;
    const double r2 = r * r;
    double p = -8.2206352466243297e-18;                // Taylor series of sin(r)/r - 1 up to r^18
    p = p * r2 + 2.8114572543455206e-15;
    p = p * r2 - 7.6471637318198164e-13;
    p = p * r2 + 1.6059043836821613e-10;
    p = p * r2 - 2.5052108385441719e-08;
    p = p * r2 + 2.7557319223985893e-06;
    p = p * r2 - 1.9841269841269841e-04;
    p = p * r2 + 8.3333333333333332e-03;
    p = p * r2 - 1.6666666666666666e-01;
    const double sin_r = r + r * (r2 * p);
    const double odd = k - 2.0 * std::floor(0.5 * k);  // 1 when k is odd: sin(x) = -sin(r)
    return static_cast<float>(sin_r - 2.0 * odd * sin_r);
}

// 4-String Tanpura / Harmonic Root Drone (Pa - Sa' - Sa' - Sa with jawari shimmer)
//
// Four strings of eight harmonics each are 32 oscillators. Their per-sample work is laid out as plain
// loops over flat arrays of 32 so that it compiles to vector code.
struct TanpuraDrone {
    static constexpr int kStrings = 4;
    static constexpr int kHarmonics = 8;
    static constexpr int kModes = kStrings * kHarmonics;  // mode i is harmonic i % 8 of string i / 8
    static constexpr float kPeriod = 5.0f;                // seconds between plucks of one string

    float phases[kModes]{};
    float ages[kStrings]{0.0f, 1.25f, 2.50f, 3.75f};
    float global_t = 0.0f;
    float smooth_gain = 0.0f;

    // Each harmonic rings down as exp(-dec * age) after its string is plucked. Rather than call exp for
    // every harmonic of every sample, the value is carried forward by one multiplication per sample, in
    // double precision, and restarted from an exact value at every pluck.
    float dec[kModes]{};
    float amp[kModes]{};
    double decay[kModes]{};
    double decay_ratio[kModes]{};
    double ratio_step[kStrings]{};  // the age step each string's decay_ratio was computed for

    // What one meend_render call needs from the drone settings, which cannot change during the call.
    struct Call {
        float target;       // gain the drone is heading for
        float a_gain;
        float dt;
        float fh[kModes];   // harmonic frequencies, 0 for those above the band limit
        int n_harm[kStrings];  // harmonics below the band limit: always a string's lowest ones

        Call(bool enabled, float sa_hz, float volume, float sr) {
            constexpr float kRatios[kStrings] = {0.75f, 1.0007f, 0.9994f, 0.50f};
            target = enabled ? clampf(volume, 0.0f, 0.8f) : 0.0f;
            a_gain = one_pole_coeff(0.06f, sr);
            dt = 1.0f / sr;
            for (int s = 0; s < kStrings; ++s) {
                float base_f = sa_hz * kRatios[s];
                n_harm[s] = 0;
                for (int h = 0; h < kHarmonics; ++h) {
                    float f = base_f * static_cast<float>(h + 1);
                    bool in_band = (n_harm[s] == h) && !(f >= 0.42f * sr);
                    if (in_band) ++n_harm[s];
                    fh[s * kHarmonics + h] = in_band ? f : 0.0f;
                }
            }
        }
    };

    void reset() {
        constexpr float kAmps[kHarmonics] = {0.36f, 0.28f, 0.23f, 0.20f, 0.16f, 0.12f, 0.08f, 0.05f};
        std::memset(phases, 0, sizeof(phases));
        ages[0] = 0.0f; ages[1] = 1.25f; ages[2] = 2.50f; ages[3] = 3.75f;
        global_t = 0.0f;
        smooth_gain = 0.0f;
        for (int s = 0; s < kStrings; ++s) {
            for (int h = 0; h < kHarmonics; ++h) {
                dec[s * kHarmonics + h] = 0.38f + static_cast<float>(h) * (h < 3 ? 0.04f : 0.14f);
                amp[s * kHarmonics + h] = kAmps[h];
            }
            restart_decay(s);
            ratio_step[s] = 0.0;
        }
    }

    void restart_decay(int s) {
        for (int i = s * kHarmonics; i < (s + 1) * kHarmonics; ++i) {
            decay[i] = std::exp(-static_cast<double>(dec[i]) * static_cast<double>(ages[s]));
        }
    }

    // Advance string s by one sample and keep `decay` equal to exp(-dec * age). The age is a float that
    // grows by a rounded step, so the ratio is tied to the step actually taken; that step only changes
    // when the age crosses a power of two.
    inline void advance_string(int s, float dt) {
        const float prev_age = ages[s];
        ages[s] += dt;
        if (ages[s] >= kPeriod) {
            ages[s] -= kPeriod;
            restart_decay(s);
            return;
        }
        const double step = static_cast<double>(ages[s]) - static_cast<double>(prev_age);
        if (step != ratio_step[s]) {
            ratio_step[s] = step;
            for (int i = s * kHarmonics; i < (s + 1) * kHarmonics; ++i) {
                decay_ratio[i] = std::exp(-static_cast<double>(dec[i]) * step);
            }
        }
        for (int i = s * kHarmonics; i < (s + 1) * kHarmonics; ++i) decay[i] *= decay_ratio[i];
    }

    inline void render_sample(const Call& c, float& out_l, float& out_r) {
        smooth_gain += c.a_gain * (c.target - smooth_gain);
        if (smooth_gain < 1e-4f) {
            out_l = 0.0f;
            out_r = 0.0f;
            return;
        }
        constexpr float kPansL[kStrings] = {0.64f, 0.54f, 0.46f, 0.37f};
        constexpr float kPansR[kStrings] = {0.36f, 0.46f, 0.54f, 0.63f};

        const float dt = c.dt;
        global_t += dt;

        // Per string: age, pluck envelope and jawari shimmer (which colours harmonics 4 and up)
        float env[kStrings];
        float age[kModes];
        float shimmer[kModes];
        for (int s = 0; s < kStrings; ++s) {
            advance_string(s, dt);
            const float a = ages[s];
            env[s] = std::min(1.0f, a / 0.045f) * std::min(1.0f, (kPeriod - a) / 0.14f);
            float jawari = 0.55f + 0.45f * sin_precise(kTwoPi * (0.28f * global_t + 0.21f * static_cast<float>(s)));
            const float shim = 0.45f + 0.55f * jawari;
            for (int h = 0; h < kHarmonics; ++h) {
                age[s * kHarmonics + h] = a;
                shimmer[s * kHarmonics + h] = (h >= 3) ? shim : 1.0f;
            }
        }

        // Per oscillator
        float mode[kModes];
        for (int i = 0; i < kModes; ++i) {
            const float ph = wrap_phase(phases[i] + c.fh[i] * dt);
            phases[i] = ph;
            // The pluck decay is exp(arg), with arg the float product -dec * age. `decay` follows
            // exp(-dec * age) for the unrounded product and `slip` is what rounding did to the product,
            // so decay * (1 + slip) is exp(arg).
            const float arg = -dec[i] * age[i];
            const double slip = static_cast<double>(arg) + static_cast<double>(dec[i]) * static_cast<double>(age[i]);
            const float ring = static_cast<float>(decay[i] + decay[i] * slip);
            mode[i] = sin_precise(kTwoPi * ph) * amp[i] * ring * shimmer[i];
        }

        float l = 0.0f;
        float r = 0.0f;
        for (int s = 0; s < kStrings; ++s) {
            float str = 0.0f;
            for (int h = 0; h < c.n_harm[s]; ++h) str += mode[s * kHarmonics + h];
            str *= env[s];
            l += str * kPansL[s];
            r += str * kPansR[s];
        }
        out_l = l * smooth_gain * 0.26f;
        out_r = r * smooth_gain * 0.26f;
    }
};

// Stereo Quadrature Micro-Chorus
struct StereoChorus {
    static constexpr int kBufSize = 4096;
    static constexpr int kMask = kBufSize - 1;
    float buf_l[kBufSize]{};
    float buf_r[kBufSize]{};
    int wp = 0;
    float lfo_phase = 0.0f;

    void reset() {
        std::memset(buf_l, 0, sizeof(buf_l));
        std::memset(buf_r, 0, sizeof(buf_r));
        wp = 0;
        lfo_phase = 0.0f;
    }

    inline float read_lin(const float* buf, float d) const {
        float rp = static_cast<float>(wp) - d;
        int i0 = static_cast<int>(std::floor(rp));
        float f = rp - static_cast<float>(i0);
        return lerpf(buf[i0 & kMask], buf[(i0 + 1) & kMask], f);
    }

    inline void process(float in_l, float in_r, float wet, float sr, float& out_l, float& out_r) {
        buf_l[wp] = in_l;
        buf_r[wp] = in_r;
        wp = (wp + 1) & kMask;

        lfo_phase = wrap_phase(lfo_phase + 0.42f / sr);
        float s_l = std::sin(kTwoPi * lfo_phase);
        float s_r = std::cos(kTwoPi * lfo_phase);

        float base_d = 0.0115f * sr;
        float depth = 0.0024f * sr;
        float tap_l = read_lin(buf_l, base_d + depth * s_l);
        float tap_r = read_lin(buf_r, base_d + depth * s_r);

        float w = clampf(wet, 0.0f, 0.75f);
        out_l = in_l * (1.0f - 0.35f * w) + (0.72f * tap_l + 0.28f * tap_r) * w * 0.75f;
        out_r = in_r * (1.0f - 0.35f * w) + (0.72f * tap_r + 0.28f * tap_l) * w * 0.75f;
    }
};

// 8-Channel Modulated Hadamard Feedback Delay Network Concert Reverb
struct HadamardFdnReverb {
    static constexpr int kN = 8;
    static constexpr int kBufSize = 16384;
    static constexpr int kMask = kBufSize - 1;
    float buf[kN][kBufSize]{};
    int wp[kN]{};
    float lp[kN]{};
    float lfo[kN]{};

    // Mutually prime lengths at 48 kHz (29.7 ms .. 72.9 ms), scaled for other sample rates
    static constexpr int kBaseLengths[kN] = {
        1427, 1699, 1993, 2297, 2591, 2903, 3187, 3499
    };
    static constexpr float kModRates[kN] = {
        0.19f, 0.23f, 0.29f, 0.31f, 0.37f, 0.41f, 0.43f, 0.53f
    };

    void reset() {
        std::memset(buf, 0, sizeof(buf));
        std::memset(wp, 0, sizeof(wp));
        std::memset(lp, 0, sizeof(lp));
        for (int i = 0; i < kN; ++i) lfo[i] = static_cast<float>(i) * 0.125f;
    }

    inline void process(float in_l, float in_r, float wet, float size, float sr, float& out_l, float& out_r) {
        if (wet <= 0.002f) {
            out_l = in_l;
            out_r = in_r;
            return;
        }
        float scale = sr / 48000.0f;
        float fb = clampf(0.45f + 0.46f * size, 0.30f, 0.92f);
        float damp = 0.34f - 0.16f * size;  // HF air absorption

        float x[kN];
        for (int i = 0; i < kN; ++i) {
            lfo[i] = wrap_phase(lfo[i] + kModRates[i] / sr);
            float d = static_cast<float>(kBaseLengths[i]) * scale + 6.5f * std::sin(kTwoPi * lfo[i]);
            d = clampf(d, 64.0f, static_cast<float>(kBufSize - 8));
            float rp = static_cast<float>(wp[i]) - d;
            int i0 = static_cast<int>(std::floor(rp));
            float f = rp - static_cast<float>(i0);
            float s = lerpf(buf[i][i0 & kMask], buf[i][(i0 + 1) & kMask], f);
            // 1-pole HF damping
            lp[i] = flush_denormal((1.0f - damp) * s + damp * lp[i]);
            x[i] = lp[i];
        }

        // Fast 8-point orthonormal Walsh-Hadamard mixing (factor 1/sqrt(8) = 0.35355339)
        float h[kN];
        for (int i = 0; i < kN; ++i) h[i] = x[i];
        for (int step = 1; step < kN; step <<= 1) {
            for (int i = 0; i < kN; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    float a = h[i + j];
                    float b = h[i + j + step];
                    h[i + j] = a + b;
                    h[i + j + step] = a - b;
                }
            }
        }
        constexpr float kNorm = 0.35355339059f;
        float mono_in = 0.5f * (in_l + in_r);
        float diff_in = 0.5f * (in_l - in_r);

        for (int i = 0; i < kN; ++i) {
            float inj = (i & 1) ? (mono_in - 0.35f * diff_in) : (mono_in + 0.35f * diff_in);
            buf[i][wp[i]] = flush_denormal(inj * 0.32f + h[i] * kNorm * fb);
            wp[i] = (wp[i] + 1) & kMask;
        }

        // Decorrelated stereo tap out
        float wet_l = (x[0] + x[2] - x[4] + x[6]) * 0.42f;
        float wet_r = (x[1] - x[3] + x[5] + x[7]) * 0.42f;

        float w = clampf(wet, 0.0f, 0.90f);
        float dry = 1.0f - 0.32f * w;
        out_l = in_l * dry + wet_l * w;
        out_r = in_r * dry + wet_r * w;
    }
};

struct Snapshot {
    MeendVoiceCmd voices[MEEND_MAX_VOICES]{};
    MeendGlobalParams params{};
};

}  // namespace

struct MeendEngine {
    float sr = 48000.0f;

    // Lock-free seqlock double buffer for control -> audio transfer
    std::atomic<uint64_t> seq{0};
    Snapshot shared{};
    Snapshot local{};

    VoiceState voices[MEEND_MAX_VOICES]{};
    TanpuraDrone drone{};
    StereoChorus chorus{};
    HadamardFdnReverb reverb{};

    float master_dc_xl = 0.0f, master_dc_yl = 0.0f;
    float master_dc_xr = 0.0f, master_dc_yr = 0.0f;
    float smooth_vol = 0.85f;
    std::atomic<int32_t> active_count{0};

    explicit MeendEngine(int32_t sample_rate)
        : sr(static_cast<float>(sample_rate > 8000 ? sample_rate : 48000)) {
        shared.params.preset = 0;
        shared.params.master_volume = 0.85f;
        shared.params.brightness = 0.55f;
        shared.params.z_sensitivity = 1.05f;
        shared.params.attack_ms = 8.0f;
        shared.params.release_ms = 420.0f;
        shared.params.reverb_wet = 0.34f;
        shared.params.reverb_size = 0.78f;
        shared.params.chorus_wet = 0.22f;
        shared.params.stereo_width = 0.65f;
        shared.params.drone_enabled = 0;
        shared.params.drone_hz = 130.81f;
        shared.params.drone_volume = 0.24f;
        local = shared;
        for (int i = 0; i < MEEND_MAX_VOICES; ++i) {
            voices[i].init(0x9E3779B9u ^ (static_cast<uint32_t>(i + 1) * 0x85EBCA6Bu));
        }
        reset();
    }

    void reset() {
        for (auto& v : voices) {
            v.reset_dsp();
            v.env = 0.0f;
            v.z = 0.0f;
            v.audible = false;
            v.last_trigger_seq = 0;
        }
        drone.reset();
        chorus.reset();
        reverb.reset();
        master_dc_xl = master_dc_yl = master_dc_xr = master_dc_yr = 0.0f;
        active_count.store(0, std::memory_order_relaxed);
    }

    void pull_snapshot() {
        // Non-blocking seqlock read: if writer is mid-copy, keep previous `local` for this 1.3ms block!
        uint64_t s1 = seq.load(std::memory_order_acquire);
        if (s1 & 1u) return;
        Snapshot tmp = shared;
        std::atomic_thread_fence(std::memory_order_acquire);
        uint64_t s2 = seq.load(std::memory_order_relaxed);
        if (s1 == s2) {
            local = tmp;
        }
    }
};

// The sound card calls meend_output_callback on its real-time thread. All that thread does for a block
// is here (mute, rendering, the meters, the oscilloscope ring, the recorder's buffer), so it never
// waits for the Python interpreter. Python reads the results from its own threads through the
// functions further down. Nothing here takes a lock.
struct MeendOutput {
    MeendEngine* engine;

    std::atomic<int32_t> muted{0};
    std::atomic<float> rms{0.0f};
    std::atomic<float> cpu_pct{0.0f};

    std::atomic<float> scope[MEEND_SCOPE_LEN];
    std::atomic<int32_t> scope_pos{0};

    // Recorder ring: the audio thread is its only writer, and it has one reader.
    static constexpr uint64_t kRecFrames = MEEND_RECORD_RING_FRAMES;  // a power of two
    std::atomic<int32_t> recording{0};
    std::atomic<uint64_t> rec_written{0};  // frames ever put in; only the audio thread moves it
    std::atomic<uint64_t> rec_read{0};     // frames ever taken out; only the reader moves it
    std::atomic<int64_t> rec_dropped{0};
    float rec[kRecFrames * 2];

    explicit MeendOutput(MeendEngine* e) : engine(e) {
        for (auto& sample : scope) sample.store(0.0f, std::memory_order_relaxed);
    }

    void record(const float* stereo, uint64_t frames) {
        const uint64_t written = rec_written.load(std::memory_order_relaxed);
        const uint64_t room = kRecFrames - (written - rec_read.load(std::memory_order_acquire));
        const uint64_t take = std::min(frames, room);
        for (uint64_t i = 0; i < take; ++i) {
            const uint64_t slot = (written + i) & (kRecFrames - 1);
            rec[2 * slot] = stereo[2 * i];
            rec[2 * slot + 1] = stereo[2 * i + 1];
        }
        rec_written.store(written + take, std::memory_order_release);
        if (take < frames) {
            rec_dropped.fetch_add(static_cast<int64_t>(frames - take), std::memory_order_relaxed);
        }
    }

    // The last min(frames, MEEND_SCOPE_LEN) samples of the block, left and right averaged
    void show(const float* stereo, uint64_t frames) {
        const uint64_t n = std::min<uint64_t>(frames, MEEND_SCOPE_LEN);
        const float* tail = stereo + 2 * (frames - n);
        int32_t pos = scope_pos.load(std::memory_order_relaxed);
        for (uint64_t i = 0; i < n; ++i) {
            scope[pos].store(0.5f * (tail[2 * i] + tail[2 * i + 1]), std::memory_order_relaxed);
            pos = (pos + 1) % MEEND_SCOPE_LEN;
        }
        scope_pos.store(pos, std::memory_order_relaxed);
    }
};

extern "C" {

MeendEngine* meend_create(int32_t sample_rate) {
    return new MeendEngine(sample_rate);
}

void meend_destroy(MeendEngine* engine) {
    delete engine;
}

void meend_reset(MeendEngine* engine) {
    if (!engine) return;
    engine->reset();
}

void meend_push_state(
    MeendEngine* engine,
    const MeendVoiceCmd* voices,
    int32_t num_voices,
    const MeendGlobalParams* params
) {
    if (!engine) return;
    uint64_t s = engine->seq.load(std::memory_order_relaxed);
    engine->seq.store(s + 1u, std::memory_order_release);

    int count = std::min(std::max(0, num_voices), MEEND_MAX_VOICES);
    for (int i = 0; i < count; ++i) {
        engine->shared.voices[i] = voices[i];
    }
    for (int i = count; i < MEEND_MAX_VOICES; ++i) {
        engine->shared.voices[i].finger_id = 0;
        engine->shared.voices[i].active = 0;
        engine->shared.voices[i].z = 0.0f;
    }
    if (params) {
        engine->shared.params = *params;
    }

    engine->seq.store(s + 2u, std::memory_order_release);
}

float meend_render(
    MeendEngine* engine,
    float* out_stereo,
    int32_t n_frames
) {
    if (!engine || !out_stereo || n_frames <= 0) return 0.0f;
    engine->pull_snapshot();

    const MeendGlobalParams& gp = engine->local.params;
    const float sr = engine->sr;
    const float target_vol = clampf(gp.master_volume, 0.0f, 1.5f);
    const float vol_a = one_pole_coeff(0.015f, sr);
    const VoiceCoeffs kc(gp, sr);
    const TanpuraDrone::Call drone_call(gp.drone_enabled != 0, clampf(gp.drone_hz, 40.0f, 520.0f), gp.drone_volume, sr);

    // Silent voices are stepped once for the whole call; only the others are rendered sample by sample.
    // The commands cannot change during a call, so a silent voice stays silent until the next one.
    int live[MEEND_MAX_VOICES];
    int n_live = 0;
    for (int v = 0; v < MEEND_MAX_VOICES; ++v) {
        VoiceState& voice = engine->voices[v];
        const MeendVoiceCmd& cmd = engine->local.voices[v];
        if (kc.silence_holds && voice.is_silent(cmd)) {
            voice.step_silent(target_preset_of(cmd, gp), kc.burst_decay, n_frames);
        } else {
            live[n_live++] = v;
        }
    }

    double energy = 0.0;
    for (int n = 0; n < n_frames; ++n) {
        float mix_l = 0.0f;
        float mix_r = 0.0f;

        for (int i = 0; i < n_live; ++i) {
            const int v = live[i];
            float vl = 0.0f, vr = 0.0f;
            engine->voices[v].render_sample(engine->local.voices[v], gp, kc, sr, vl, vr);
            mix_l += vl;
            mix_r += vr;
        }

        // Optional built-in 4-string Tanpura / Root Drone
        float dl = 0.0f, dr = 0.0f;
        engine->drone.render_sample(drone_call, dl, dr);
        mix_l += dl;
        mix_r += dr;

        // Stereo Micro-Chorus
        float cl = 0.0f, cr = 0.0f;
        engine->chorus.process(mix_l, mix_r, gp.chorus_wet, sr, cl, cr);

        // 8-Channel Hadamard FDN Concert Reverb
        float rl = 0.0f, rr = 0.0f;
        engine->reverb.process(cl, cr, gp.reverb_wet, gp.reverb_size, sr, rl, rr);

        // Master DC blocker (18 Hz)
        float yl = rl - engine->master_dc_xl + 0.9976f * engine->master_dc_yl;
        engine->master_dc_xl = rl;
        engine->master_dc_yl = flush_denormal(yl);

        float yr = rr - engine->master_dc_xr + 0.9976f * engine->master_dc_yr;
        engine->master_dc_xr = rr;
        engine->master_dc_yr = flush_denormal(yr);

        // Master volume + transparent soft-knee analog saturation + brickwall safety guard
        engine->smooth_vol += vol_a * (target_vol - engine->smooth_vol);
        float sl = yl * engine->smooth_vol;
        float sr_out = yr * engine->smooth_vol;

        // Transparent soft limiter above 0.78
        if (std::fabs(sl) > 0.78f) {
            float sign = sl >= 0.0f ? 1.0f : -1.0f;
            sl = sign * (0.78f + 0.20f * std::tanh((std::fabs(sl) - 0.78f) / 0.20f));
        }
        if (std::fabs(sr_out) > 0.78f) {
            float sign = sr_out >= 0.0f ? 1.0f : -1.0f;
            sr_out = sign * (0.78f + 0.20f * std::tanh((std::fabs(sr_out) - 0.78f) / 0.20f));
        }

        if (!std::isfinite(sl)) sl = 0.0f;
        if (!std::isfinite(sr_out)) sr_out = 0.0f;
        sl = clampf(sl, -0.99f, 0.99f);
        sr_out = clampf(sr_out, -0.99f, 0.99f);

        out_stereo[2 * n] = sl;
        out_stereo[2 * n + 1] = sr_out;
        energy += static_cast<double>(sl * sl + sr_out * sr_out);
    }

    int32_t alive = 0;
    for (int v = 0; v < MEEND_MAX_VOICES; ++v) {
        if (engine->voices[v].audible) ++alive;
    }
    engine->active_count.store(alive, std::memory_order_relaxed);
    return static_cast<float>(std::sqrt(energy / (2.0 * static_cast<double>(n_frames)) + 1e-18));
}

int32_t meend_active_voice_count(MeendEngine* engine) {
    if (!engine) return 0;
    return engine->active_count.load(std::memory_order_relaxed);
}

MeendOutput* meend_output_create(MeendEngine* engine) {
    if (!engine) return nullptr;
    return new MeendOutput(engine);
}

void meend_output_destroy(MeendOutput* output) {
    delete output;
}

int meend_output_callback(
    const void* /*input*/,
    void* out_stereo,
    unsigned long n_frames,
    const void* /*time_info*/,
    unsigned long /*status_flags*/,
    void* output
) {
    MeendOutput* o = static_cast<MeendOutput*>(output);
    float* out = static_cast<float*>(out_stereo);
    if (!o || !out || n_frames == 0) return 0;  // 0 is paContinue
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t frames = n_frames;

    if (o->muted.load(std::memory_order_relaxed)) {
        std::memset(out, 0, frames * 2 * sizeof(float));
        o->rms.store(0.0f, std::memory_order_relaxed);
        o->cpu_pct.store(0.0f, std::memory_order_relaxed);
        return 0;
    }

    o->rms.store(meend_render(o->engine, out, static_cast<int32_t>(frames)), std::memory_order_relaxed);
    if (o->recording.load(std::memory_order_acquire)) o->record(out, frames);
    o->show(out, frames);

    const double took_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double budget_s = static_cast<double>(frames) / static_cast<double>(o->engine->sr);
    const float cpu = static_cast<float>(100.0 * took_s / std::max(1e-6, budget_s));
    o->cpu_pct.store(0.92f * o->cpu_pct.load(std::memory_order_relaxed) + 0.08f * cpu, std::memory_order_relaxed);
    return 0;
}

void meend_output_set_muted(MeendOutput* output, int32_t muted) {
    if (output) output->muted.store(muted ? 1 : 0, std::memory_order_relaxed);
}

float meend_output_rms(MeendOutput* output) {
    return output ? output->rms.load(std::memory_order_relaxed) : 0.0f;
}

float meend_output_cpu_pct(MeendOutput* output) {
    return output ? output->cpu_pct.load(std::memory_order_relaxed) : 0.0f;
}

void meend_output_read_scope(MeendOutput* output, float* out_mono) {
    if (!output || !out_mono) return;
    const int32_t pos = output->scope_pos.load(std::memory_order_relaxed);
    for (int i = 0; i < MEEND_SCOPE_LEN; ++i) {
        out_mono[i] = output->scope[(pos + i) % MEEND_SCOPE_LEN].load(std::memory_order_relaxed);
    }
}

void meend_output_set_recording(MeendOutput* output, int32_t on) {
    if (!output) return;
    if (on) {
        output->rec_read.store(output->rec_written.load(std::memory_order_acquire), std::memory_order_release);
        output->rec_dropped.store(0, std::memory_order_relaxed);
    }
    output->recording.store(on ? 1 : 0, std::memory_order_release);
}

int32_t meend_output_read_recording(MeendOutput* output, float* out_stereo, int32_t max_frames) {
    if (!output || !out_stereo || max_frames <= 0) return 0;
    const uint64_t read = output->rec_read.load(std::memory_order_relaxed);
    const uint64_t waiting = output->rec_written.load(std::memory_order_acquire) - read;
    const uint64_t take = std::min<uint64_t>(waiting, static_cast<uint64_t>(max_frames));
    for (uint64_t i = 0; i < take; ++i) {
        const uint64_t slot = (read + i) & (MeendOutput::kRecFrames - 1);
        out_stereo[2 * i] = output->rec[2 * slot];
        out_stereo[2 * i + 1] = output->rec[2 * slot + 1];
    }
    output->rec_read.store(read + take, std::memory_order_release);
    return static_cast<int32_t>(take);
}

int64_t meend_output_recording_dropped(MeendOutput* output) {
    return output ? output->rec_dropped.load(std::memory_order_relaxed) : 0;
}

}  // extern "C"
