#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

// Shared scalar-layout C++ parameter block for BOTH production Gamescope and fg_headless_runner.
// Exact field order and defaults match src/shaders/fg_params_block.h (41 floats = 164 bytes).
struct FgTunableParams_t
{
    // Luma & Pyramid (4)
    float census_eps_min         = 0.015f;
    float census_eps_max         = 0.035f;
    float census_noise_gain      = 0.5f;
    float pyramid_census_eps     = 0.015f;

    // Optical Flow (16)
    float census_cost_weight     = 0.125f;
    float luma_cost_weight       = 0.55f;
    float zero_flow_prior        = 0.0018f;
    float temporal_flow_prior    = 0.0014f;
    float neighbor_smooth_weight = 0.015f;
    float dis_grad_reg           = 0.004f;
    float lk_clamp               = 0.45f;
    float temporal_gate          = 2.20f;
    float temporal_blend         = 0.20f;
    float occl_err_lo            = 0.14f;
    float occl_err_hi            = 0.45f;
    float occl_div_weight        = 0.55f;
    float div_lo                 = 1.20f;
    float div_hi                 = 4.50f;
    float conf_err_lo            = 0.08f;
    float conf_err_hi            = 0.40f;

    // Warp, Anti-Ghosting, Particle Guard & HUD Protection (20)
    float scene_cut_thresh       = 0.18f;
    float flow_scale             = 1.0f;
    float sharpness              = 0.0f;
    float ycocg_gamma            = 0.90f;
    float photo_conf_lo          = 0.025f;
    float photo_conf_hi          = 0.11f;
    float occl_blend_weight      = 0.80f;
    float occl_safe_occl_thresh  = 0.45f;
    float occl_safe_err_thresh   = 0.08f;
    float fallback_warp_err      = 0.10f;
    float particle_static_lo     = 0.20f;
    float particle_static_hi     = 0.42f;
    float particle_warp_lo       = 0.08f;
    float particle_warp_hi       = 0.22f;
    float particle_weight        = 0.90f;
    float best4_early_out_sq     = 1.44f;
    float hud_static_lo          = 0.008f;
    float hud_static_hi          = 0.025f;
    float hud_edge_lo            = 0.08f;
    float hud_edge_hi            = 0.22f;
    float ui_protect_strength    = 1.0f;
};

static constexpr size_t k_nFgParamCount = 41u;
static_assert( sizeof( FgTunableParams_t ) == k_nFgParamCount * sizeof( float ), "FgTunableParams_t must remain 41 tightly packed floats matching GLSL scalar layout" );

enum class FgParamSource : uint8_t
{
    Default = 0,
    Preset  = 1,
    File    = 2,
    Cli     = 3,
};

inline const char *FgParamSourceName( FgParamSource s )
{
    switch ( s )
    {
        case FgParamSource::Preset: return "preset";
        case FgParamSource::File:   return "file";
        case FgParamSource::Cli:    return "CLI";
        default:                    return "default";
    }
}

struct FgParamBound_t { const char *name; float minVal; float maxVal; };
static constexpr FgParamBound_t k_FgParamBounds[k_nFgParamCount] = {
    { "census_eps_min", 0.001f, 0.25f },
    { "census_eps_max", 0.002f, 0.5f },
    { "census_noise_gain", 0.0f, 5.0f },
    { "pyramid_census_eps", 0.001f, 0.25f },
    { "census_cost_weight", 0.0f, 4.0f },
    { "luma_cost_weight", 0.0f, 5.0f },
    { "zero_flow_prior", 0.0f, 0.5f },
    { "temporal_flow_prior", 0.0f, 0.5f },
    { "neighbor_smooth_weight", 0.0f, 1.0f },
    { "dis_grad_reg", 0.0001f, 1.0f },
    { "lk_clamp", 0.05f, 2.0f },
    { "temporal_gate", 0.0f, 10.0f },
    { "temporal_blend", 0.0f, 0.95f },
    { "occl_err_lo", 0.005f, 0.5f },
    { "occl_err_hi", 0.05f, 1.0f },
    { "occl_div_weight", 0.0f, 3.0f },
    { "div_lo", 0.05f, 5.0f },
    { "div_hi", 0.5f, 20.0f },
    { "conf_err_lo", 0.005f, 0.5f },
    { "conf_err_hi", 0.05f, 1.0f },
    { "scene_cut_thresh", 0.001f, 1.0f },
    { "flow_scale", 0.25f, 4.0f },
    { "sharpness", 0.0f, 1.0f },
    { "ycocg_gamma", 0.1f, 3.0f },
    { "photo_conf_lo", 0.001f, 0.5f },
    { "photo_conf_hi", 0.02f, 1.0f },
    { "occl_blend_weight", 0.0f, 1.0f },
    { "occl_safe_occl_thresh", 0.05f, 1.0f },
    { "occl_safe_err_thresh", 0.005f, 0.5f },
    { "fallback_warp_err", 0.001f, 1.0f },
    { "particle_static_lo", 0.01f, 0.8f },
    { "particle_static_hi", 0.05f, 1.0f },
    { "particle_warp_lo", 0.005f, 0.5f },
    { "particle_warp_hi", 0.05f, 1.0f },
    { "particle_weight", 0.0f, 1.0f },
    { "best4_early_out_sq", 0.0f, 100.0f },
    { "hud_static_lo", 0.001f, 0.25f },
    { "hud_static_hi", 0.005f, 0.6f },
    { "hud_edge_lo", 0.005f, 0.5f },
    { "hud_edge_hi", 0.05f, 1.0f },
    { "ui_protect_strength", 0.0f, 1.0f },
};

struct FgParamSources_t
{
    FgParamSource sources[k_nFgParamCount]{};

    void set( size_t idx, FgParamSource src )
    {
        if ( idx < k_nFgParamCount )
            sources[idx] = src;
    }

    bool setByName( const char *name, FgParamSource src )
    {
        for ( size_t i = 0; i < k_nFgParamCount; i++ )
        {
            if ( std::strcmp( k_FgParamBounds[i].name, name ) == 0 )
            {
                sources[i] = src;
                return true;
            }
        }
        return false;
    }
};

inline bool ValidateFgParams( const FgTunableParams_t &p, std::string *pErr = nullptr )
{
    auto fail = [&]( const std::string &msg ) {
        if ( pErr ) *pErr = msg;
        return false;
    };

    const float *arr = reinterpret_cast<const float *>( &p );
    for ( size_t i = 0; i < k_nFgParamCount; i++ )
    {
        if ( !std::isfinite( arr[i] ) )
            return fail( std::string( "Non-finite (NaN/Inf) value for key: " ) + k_FgParamBounds[i].name );
        if ( arr[i] < k_FgParamBounds[i].minVal || arr[i] > k_FgParamBounds[i].maxVal )
            return fail( std::string( "Out of bounds for key: " ) + k_FgParamBounds[i].name );
    }

    auto reqLt = [&]( const char *loName, float lo, const char *hiName, float hi ) {
        if ( !( lo < hi ) )
            return fail( std::string( "Invalid smoothstep range: " ) + loName + " (" + std::to_string( lo ) + ") must be < " + hiName + " (" + std::to_string( hi ) + ")" );
        return true;
    };

    if ( p.census_eps_min > p.census_eps_max )
        return fail( "census_eps_min must be <= census_eps_max" );
    if ( !reqLt( "occl_err_lo", p.occl_err_lo, "occl_err_hi", p.occl_err_hi ) ) return false;
    if ( !reqLt( "div_lo", p.div_lo, "div_hi", p.div_hi ) ) return false;
    if ( !reqLt( "conf_err_lo", p.conf_err_lo, "conf_err_hi", p.conf_err_hi ) ) return false;
    if ( !reqLt( "photo_conf_lo", p.photo_conf_lo, "photo_conf_hi", p.photo_conf_hi ) ) return false;
    if ( !reqLt( "particle_static_lo", p.particle_static_lo, "particle_static_hi", p.particle_static_hi ) ) return false;
    if ( !reqLt( "particle_warp_lo", p.particle_warp_lo, "particle_warp_hi", p.particle_warp_hi ) ) return false;
    if ( !reqLt( "hud_static_lo", p.hud_static_lo, "hud_static_hi", p.hud_static_hi ) ) return false;
    if ( !reqLt( "hud_edge_lo", p.hud_edge_lo, "hud_edge_hi", p.hud_edge_hi ) ) return false;
    if ( p.flow_scale <= 0.0f || p.lk_clamp <= 0.0f || p.dis_grad_reg <= 0.0f )
        return fail( "flow_scale, lk_clamp, and dis_grad_reg must be > 0" );

    return true;
}

// Strict zero-dependency JSON object loader:
// Rejects unknown keys, duplicate keys, NaN/Inf, malformed syntax, and invalid lo >= hi smoothstep pairs.
// Keys absent from a partial JSON retain their pre-seeded values in `out` (and their existing source in `pSources`).
inline bool LoadFgParamsFromJsonFile( const char *pszPath, FgTunableParams_t &out, std::string *pErr = nullptr, FgParamSources_t *pSources = nullptr )
{
    auto fail = [&]( const std::string &msg ) {
        if ( pErr ) *pErr = msg;
        return false;
    };

    if ( !pszPath || !pszPath[0] )
        return fail( "Empty params path" );

    std::ifstream ifs( pszPath );
    if ( !ifs.is_open() )
        return fail( std::string( "Cannot open params file: " ) + pszPath );

    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string s = oss.str();

    FgTunableParams_t tmp = out;
    FgParamSources_t tmpSources = pSources ? *pSources : FgParamSources_t{};
    float *tmpArr = reinterpret_cast<float *>( &tmp );

    std::unordered_map<std::string, size_t> fieldIdx;
    fieldIdx.reserve( k_nFgParamCount );
    for ( size_t i = 0; i < k_nFgParamCount; i++ )
        fieldIdx[k_FgParamBounds[i].name] = i;

    size_t pos = 0;
    auto skipWs = [&]() {
        while ( pos < s.size() && std::isspace( static_cast<unsigned char>( s[pos] ) ) )
            pos++;
    };

    skipWs();
    if ( pos >= s.size() || s[pos] != '{' )
        return fail( "Expected '{' at start of JSON object" );
    pos++;

    std::unordered_set<std::string> seen;
    skipWs();
    while ( pos < s.size() && s[pos] != '}' )
    {
        if ( s[pos] != '"' )
            return fail( "Expected '\"' for JSON key" );
        pos++;
        size_t kStart = pos;
        while ( pos < s.size() && s[pos] != '"' )
            pos++;
        if ( pos >= s.size() )
            return fail( "Unterminated JSON key string" );
        std::string key = s.substr( kStart, pos - kStart );
        pos++; // skip closing '"'

        if ( !seen.insert( key ).second )
            return fail( "Duplicate key in fg_params.json: " + key );
        auto it = fieldIdx.find( key );
        if ( it == fieldIdx.end() )
            return fail( "Unknown key in fg_params.json: " + key );

        skipWs();
        if ( pos >= s.size() || s[pos] != ':' )
            return fail( "Expected ':' after key: " + key );
        pos++;
        skipWs();

        // Strictly accept only JSON numbers (reject NaN/Inf/strings/booleans)
        if ( pos >= s.size() || ( !( std::isdigit( static_cast<unsigned char>( s[pos] ) ) || s[pos] == '-' || s[pos] == '+' ) ) )
            return fail( "Expected finite JSON number for key: " + key );

        char *endPtr = nullptr;
        float val = std::strtof( s.c_str() + pos, &endPtr );
        if ( !endPtr || endPtr == s.c_str() + pos || !std::isfinite( val ) )
            return fail( "Invalid or non-finite number for key: " + key );
        pos = size_t( endPtr - s.c_str() );

        tmpArr[it->second] = val;
        tmpSources.set( it->second, FgParamSource::File );

        skipWs();
        if ( pos < s.size() && s[pos] == ',' )
        {
            pos++;
            skipWs();
            if ( pos < s.size() && s[pos] == '}' )
                return fail( "Trailing comma not allowed in strict JSON" );
        }
        else if ( pos < s.size() && s[pos] != '}' )
        {
            return fail( "Expected ',' or '}' after value for key: " + key );
        }
    }

    if ( pos >= s.size() || s[pos] != '}' )
        return fail( "Missing closing '}' in JSON object" );
    pos++;
    skipWs();
    if ( pos != s.size() )
        return fail( "Trailing characters after closing '}'" );

    if ( !ValidateFgParams( tmp, pErr ) )
        return false;

    out = tmp;
    if ( pSources )
        *pSources = tmpSources;
    return true;
}

inline std::string FormatFgParamsConfigJson( const FgTunableParams_t &p, const FgParamSources_t &src, int flowDiv, FgParamSource flowDivSrc )
{
    const float *arr = reinterpret_cast<const float *>( &p );
    std::string out;
    out.reserve( 2400u );
    char buf[192];
    std::snprintf( buf, sizeof( buf ), "{\"flow_div\":{\"value\":%d,\"source\":\"%s\"},\"params\":{", flowDiv, FgParamSourceName( flowDivSrc ) );
    out += buf;
    for ( size_t i = 0; i < k_nFgParamCount; i++ )
    {
        std::snprintf( buf, sizeof( buf ), "%s\"%s\":{\"value\":%.9g,\"source\":\"%s\"}",
            ( i == 0u ? "" : "," ), k_FgParamBounds[i].name, double( arr[i] ), FgParamSourceName( src.sources[i] ) );
        out += buf;
    }
    out += "}}";
    return out;
}
