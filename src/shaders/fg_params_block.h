// Shared scalar-layout GLSL parameter block for Gamescope FrameGen (FG-Lab Phase B Fixes).
// Exact layout & defaults MUST match FgTunableParams_t in src/fg_params.hpp (41 floats = 164 bytes).
#ifndef FG_PARAMS_BLOCK_H_
#define FG_PARAMS_BLOCK_H_

struct FgParams_t {
    // Luma & Pyramid (4)
    float census_eps_min;         // default: 0.015
    float census_eps_max;         // default: 0.035
    float census_noise_gain;      // default: 0.50
    float pyramid_census_eps;     // default: 0.015

    // Optical Flow (16)
    float census_cost_weight;     // default: 0.125
    float luma_cost_weight;       // default: 0.55
    float zero_flow_prior;        // default: 0.0018
    float temporal_flow_prior;    // default: 0.0014
    float neighbor_smooth_weight; // default: 0.015
    float dis_grad_reg;           // default: 0.004
    float lk_clamp;               // default: 0.45
    float temporal_gate;          // default: 2.20
    float temporal_blend;         // default: 0.20
    float occl_err_lo;            // default: 0.14
    float occl_err_hi;            // default: 0.45
    float occl_div_weight;        // default: 0.55
    float div_lo;                 // default: 1.20
    float div_hi;                 // default: 4.50
    float conf_err_lo;            // default: 0.08
    float conf_err_hi;            // default: 0.40

    // Warp, Anti-Ghosting, Particle Guard & HUD Protection (20)
    float scene_cut_thresh;       // default: 0.18
    float flow_scale;             // default: 1.0
    float sharpness;              // default: 0.0 (pre-FSR default)
    float ycocg_gamma;            // default: 0.90
    float photo_conf_lo;          // default: 0.025
    float photo_conf_hi;          // default: 0.11
    float occl_blend_weight;      // default: 0.80
    float occl_safe_occl_thresh;  // default: 0.45
    float occl_safe_err_thresh;   // default: 0.08
    float fallback_warp_err;      // default: 0.10
    float particle_static_lo;     // default: 0.20
    float particle_static_hi;     // default: 0.42
    float particle_warp_lo;       // default: 0.08
    float particle_warp_hi;       // default: 0.22
    float particle_weight;        // default: 0.90
    float best4_early_out_sq;     // default: 1.44
    float hud_static_lo;          // default: 0.008
    float hud_static_hi;          // default: 0.025
    float hud_edge_lo;            // default: 0.08
    float hud_edge_hi;            // default: 0.22
    float ui_protect_strength;    // default: 1.0
};


// Bit-exact IEEE-754 float32 accessor for --debug-param-echo (u_debugMode == 5u).
// Field indices 0..40 match FgParams_t and k_FgParamBounds[41] identically.
uint fgParamEchoBits(FgParams_t p, uint idx) {
    float v = 0.0;
    switch (idx) {
        case 0u:  v = p.census_eps_min; break;
        case 1u:  v = p.census_eps_max; break;
        case 2u:  v = p.census_noise_gain; break;
        case 3u:  v = p.pyramid_census_eps; break;
        case 4u:  v = p.census_cost_weight; break;
        case 5u:  v = p.luma_cost_weight; break;
        case 6u:  v = p.zero_flow_prior; break;
        case 7u:  v = p.temporal_flow_prior; break;
        case 8u:  v = p.neighbor_smooth_weight; break;
        case 9u:  v = p.dis_grad_reg; break;
        case 10u: v = p.lk_clamp; break;
        case 11u: v = p.temporal_gate; break;
        case 12u: v = p.temporal_blend; break;
        case 13u: v = p.occl_err_lo; break;
        case 14u: v = p.occl_err_hi; break;
        case 15u: v = p.occl_div_weight; break;
        case 16u: v = p.div_lo; break;
        case 17u: v = p.div_hi; break;
        case 18u: v = p.conf_err_lo; break;
        case 19u: v = p.conf_err_hi; break;
        case 20u: v = p.scene_cut_thresh; break;
        case 21u: v = p.flow_scale; break;
        case 22u: v = p.sharpness; break;
        case 23u: v = p.ycocg_gamma; break;
        case 24u: v = p.photo_conf_lo; break;
        case 25u: v = p.photo_conf_hi; break;
        case 26u: v = p.occl_blend_weight; break;
        case 27u: v = p.occl_safe_occl_thresh; break;
        case 28u: v = p.occl_safe_err_thresh; break;
        case 29u: v = p.fallback_warp_err; break;
        case 30u: v = p.particle_static_lo; break;
        case 31u: v = p.particle_static_hi; break;
        case 32u: v = p.particle_warp_lo; break;
        case 33u: v = p.particle_warp_hi; break;
        case 34u: v = p.particle_weight; break;
        case 35u: v = p.best4_early_out_sq; break;
        case 36u: v = p.hud_static_lo; break;
        case 37u: v = p.hud_static_hi; break;
        case 38u: v = p.hud_edge_lo; break;
        case 39u: v = p.hud_edge_hi; break;
        case 40u: v = p.ui_protect_strength; break;
        default:  return 0u;
    }
    return floatBitsToUint(v);
}

#endif
