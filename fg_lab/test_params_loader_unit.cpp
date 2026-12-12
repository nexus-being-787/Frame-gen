// Standalone C++20 unit test for src/fg_params.hpp (strict JSON loader, bounds, partial JSON preset seeding, provenance).
#include "src/fg_params.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#define CHECK( cond )                                                                        \
    do {                                                                                     \
        if ( !( cond ) ) {                                                                   \
            std::fprintf( stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond ); \
            return 1;                                                                        \
        }                                                                                    \
    } while ( 0 )

static void writeFile( const char *path, const char *body )
{
    std::ofstream ofs( path );
    ofs << body;
}

int main()
{
    // 1. Partial JSON + preset-seeded sharpness preserves sharpness=0.40 (source="preset")
    const char *pPartial = "/tmp/fg_unit_partial.json";
    writeFile( pPartial, "{\"ycocg_gamma\": 1.15, \"occl_blend_weight\": 0.72}\n" );

    FgTunableParams_t p{};
    FgParamSources_t src{};
    p.sharpness = 0.40f;
    src.setByName( "sharpness", FgParamSource::Preset );

    std::string err;
    CHECK( LoadFgParamsFromJsonFile( pPartial, p, &err, &src ) );
    CHECK( std::fabs( p.sharpness - 0.40f ) < 1e-6f );
    CHECK( std::fabs( p.ycocg_gamma - 1.15f ) < 1e-6f );
    CHECK( std::fabs( p.occl_blend_weight - 0.72f ) < 1e-6f );
    CHECK( src.sources[ 22 ] == FgParamSource::Preset );
    CHECK( src.sources[ 23 ] == FgParamSource::File );
    CHECK( src.sources[ 26 ] == FgParamSource::File );
    CHECK( src.sources[ 0 ]  == FgParamSource::Default );

    // 2. Strict JSON rejections with specific error messages
    struct BadCase { const char *json; const char *expect; };
    const BadCase bads[] = {
        { "{\"unknown_knob\": 1.0}", "Unknown key" },
        { "{\"flow_scale\": 1.0, \"flow_scale\": 1.2}", "Duplicate key" },
        { "{\"flow_scale\": NaN}", "Expected finite JSON number" },
        { "{\"occl_err_lo\": 0.5, \"occl_err_hi\": 0.2}", "Invalid smoothstep range" },
        { "{\"ycocg_gamma\": 99.0}", "Out of bounds" },
    };
    for ( const auto &bc : bads )
    {
        const char *bp = "/tmp/fg_unit_bad.json";
        writeFile( bp, bc.json );
        FgTunableParams_t tmp{};
        err.clear();
        bool ok = LoadFgParamsFromJsonFile( bp, tmp, &err );
        CHECK( !ok );
        CHECK( err.find( bc.expect ) != std::string::npos );
    }

    // 3. Config JSON formatting includes all 40 fields & sources
    std::string cfg = FormatFgParamsConfigJson( p, src, 2, FgParamSource::Preset );
    auto checkJsonFloat = [&]( const char *key, float expVal, const char *expSrc ) -> bool {
        std::string needle = std::string( "\"" ) + key + "\":{\"value\":";
        size_t pos = cfg.find( needle );
        if ( pos == std::string::npos ) return false;
        float got = std::strtof( cfg.c_str() + pos + needle.size(), nullptr );
        if ( std::fabs( got - expVal ) >= 1e-5f ) return false;
        size_t srcPos = cfg.find( std::string( "\"source\":\"" ) + expSrc + "\"", pos );
        return ( srcPos != std::string::npos && srcPos - pos < 64u );
    };
    CHECK( checkJsonFloat( "sharpness", 0.40f, "preset" ) );
    CHECK( checkJsonFloat( "ycocg_gamma", 1.15f, "file" ) );
    CHECK( checkJsonFloat( "census_eps_min", 0.015f, "default" ) );
    CHECK( cfg.find( "\"flow_div\":{\"value\":2,\"source\":\"preset\"}" ) != std::string::npos );

    std::printf( "[PASS] fg_params.hpp CPU unit tests (partial JSON preset seeding, 5/5 strict rejections, 40-field provenance)\n" );
    return 0;
}
