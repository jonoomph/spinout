# shaders.py

# What every shader that lights the world includes (after its ``#version`` line).
#
# Colours are given as they look on screen (sRGB) and light is worked in linear
# light, so a colour is ``decoded`` before it is lit; the shader's last step
# encodes the result again.  The light is the sun's (``light_color`` along
# ``light_dir``) and the sky's: ``sky_light`` on a face looking straight up,
# ``ground_light`` (what the ground throws back) on one looking straight down,
# and a share of each between (``render.regenerate_sky_for_sun``).
LIGHT_GLSL = """
uniform vec3 sky_light;
uniform vec3 ground_light;
vec3 sky_lit(vec3 n) { return mix(ground_light, sky_light, 0.5 + 0.5 * n.y); }
vec3 decoded(vec3 c) { return pow(max(c, 0.0), vec3(2.2)); }
// Headlamps were set by eye on colours that were not decoded: on decoded ones the same
// look takes this much more light.  (Buildings and plants decoded theirs all along.)
const float HEADLAMPS = 2.5;
"""


def with_light(source: str) -> str:
    """``source`` with ``LIGHT_GLSL`` after its ``#version`` line."""
    assert source.count("#version 330\n") == 1
    return source.replace("#version 330\n", "#version 330\n" + LIGHT_GLSL, 1)

vertex_shader = '''
#version 330
in vec3  in_vert;
in vec4  in_color;
// Optional: meshes without it are lit as flat ground, and say so with ``has_normals`` 0.  (What a
// mesh leaves out is read as whatever the card has in that slot, and no slot can be trusted: in
// slot 2 an NVIDIA card has (0, 0, 1), a wall facing north; and once the relief, which has normals,
// has been drawn, what is left in its slot is undefined.)
layout(location = 12) in vec3 in_normal;
uniform float has_normals;
uniform mat4 mvp;
uniform vec3 cam_pos;
uniform float point_size;
out vec4  color;
out float dist;
out vec3  v_pos;
out vec3  v_normal;

void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    gl_PointSize = point_size;
    color = in_color;
    dist  = length(in_vert - cam_pos);
    v_pos = in_vert;
    v_normal = has_normals > 0.5 ? in_normal : vec3(0.0);
}
'''

fragment_shader = '''
#version 330
in vec4  color;
in float dist;
in vec3  v_pos;
in vec3  v_normal;

uniform float wetness;
uniform float fog_density;
uniform vec3  fog_color;
uniform vec3  cam_pos;
uniform float sky_brightness;
uniform float noise_scale;  // >0 asphalt/gravel, <0 concrete
uniform int terrain_mode;   // 0 none, 1 grass, 2 dirt/sand, 3 snow
uniform float rain_strength;
uniform float rain_time;
uniform float ambient_k;
uniform vec3  light_dir;
uniform vec3  light_color;
uniform vec3  headlight_pos0;
uniform vec3  headlight_pos1;
uniform vec3  headlight_dir;
uniform float headlight_intensity;
uniform float headlight_range;
uniform float grade_min_y;
uniform float grade_max_y;
// 0: alpha is alpha.  1: paint (lines and marks), alpha its condition, 1 whole
// to 0 gone.  2: the ragged edges of a road, alpha how much of the ground is
// covered; 2 or more (less 2) for the second noise pattern.  See roads/paint.py.
uniform int paint_mode;

out vec4 fragColor;

// simple value noise
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }
float valueNoise(vec2 p){
    vec2 i=floor(p), f=fract(p);
    f=f*f*(3.0-2.0*f);
    float a=hash(i+vec2(0,0));
    float b=hash(i+vec2(1,0));
    float c=hash(i+vec2(0,1));
    float d=hash(i+vec2(1,1));
    return mix(mix(a,b,f.x), mix(c,d,f.x), f.y);
}
float fbm(vec2 p){
    float v=0.0, amp=0.6;
    for(int i=0;i<4;i++){ v+=amp*valueNoise(p); p*=2.0; amp*=0.5; }
    return v;
}

// exp2 fog with mild height bias
float fogFactor(float d, float density, float y){
    float dens = max(density, 0.0);
    float heightBias = clamp(0.20 * exp(-0.02 * max(y, 0.0)), 0.0, 0.20);
    float dd = d * (1.0 + heightBias);
    float f = exp(-dens * dens * dd * dd);
    return clamp(f, 0.0, 1.0);
}

// A noise octave at ``freq`` cycles a metre that settles to its average once
// it is finer than the pixels (``px`` metres a pixel), so it never shimmers.
float octave(vec2 p, float freq, float px) {
    return mix(valueNoise(p * freq), 0.5, clamp(px * freq * 1.5 - 0.35, 0.0, 1.0));
}

void main() {
    vec3 base = decoded(color.rgb);
    float alpha = color.a;
    if (paint_mode != 0) {
        float px = max(length(fwidth(v_pos.xz)), 1e-4);
        float c = color.a;
        vec2 P = v_pos.xz;
        if (paint_mode == 1) {
            // Paint wears thin, then through: chips and scuffs a hand across,
            // patches where tyres cross it, the asphalt showing in specks.
            c = clamp(c, 0.0, 1.0);
            float n = 0.45 * octave(P, 1.1, px) + 0.33 * octave(P, 5.5, px) + 0.22 * octave(P, 29.0, px);
            float soft = 0.025 + px * 0.6;
            float cover = max(smoothstep(n - soft, n + soft, 0.19 + 0.755 * c), smoothstep(0.93, 0.97, c));
            alpha = cover * mix(0.35, 1.0, smoothstep(0.15, 1.0, c));
        } else {
            // The ground's edge: wavy over metres, ragged over a hand, mixed in grains.
            float second = step(1.5, c);
            c -= 2.0 * second;
            P += second * vec2(41.3, -17.9);
            float n = 0.36 * valueNoise(P * 0.38) + 0.30 * octave(P, 1.7, px)
                    + 0.20 * octave(P, 7.5, px) + 0.14 * octave(P, 31.0, px);
            float soft = 0.02 + px * 0.5;
            alpha = smoothstep(n - soft, n + soft, c * 1.08 - 0.02);
            // Stones and clods in gravel and earth (not grass, on the second pattern), broken up
            // finely close to; turned off the noise's own grid, which would show as tiles.
            vec2 R = mat2(0.80, -0.60, 0.60, 0.80) * P;
            base *= mix(0.84 + 0.32 * octave(R, 17.0, px), 1.0, second);
        }
        if (alpha < 0.01) discard;
    }

    // subtle terrain texturing
    vec2 texP = v_pos.xz * 0.1;
    if (terrain_mode == 1) {           // grass
        float g = fbm(texP * 1.5);
        base *= 0.8 + 0.4 * g;
    } else if (terrain_mode == 2) {    // dirt/sand
        float g = valueNoise(texP * 8.0);
        base *= 0.9 + 0.1 * g;
    } else if (terrain_mode == 3) {    // snow
        float g = fbm(texP * 2.0);
        base = base * (0.9 + 0.1 * g) + vec3(g * 0.15);
    }

    // road noise
    float scale = abs(noise_scale);
    if (scale > 0.0) {
        vec2 P = v_pos.xz * scale * 0.1;
        float n = fbm(P) - 0.5;
        float amp = (noise_scale < 0.0) ? 0.35 : 0.25;
        base *= 1.0 + n * amp;
        if (noise_scale < 0.0) base *= 0.9;
    }

    // Rain darkens the ground, more in some patches than others (where water lies); the wet
    // shine below does the rest.  Nothing moves on it: a moving pattern under the headlights
    // reads as swirling paint, not water.
    float rain = clamp(rain_strength, 0.0, 1.0);
    if (rain > 0.001) {
        float patch = valueNoise(v_pos.xz * 0.35) * 0.6 + valueNoise(v_pos.xz * 1.3 + vec2(5.1, -2.7)) * 0.4;
        base *= mix(1.0, mix(0.88, 0.70, patch), rain);
    }

    // wet-road shine: random roughness per patch, zero when dry
    float wet_mask = smoothstep(0.02, 0.35, clamp(wetness + rain * 0.45, 0.0, 1.0));
    // Snow lying on a road (the second pattern of a road's ragged layers, on snowy ground) is
    // dry, rain or not: only a little of the shine.  Where it is thin, ``wetroad.py`` wets it.
    if (paint_mode == 2 && terrain_mode == 3 && color.a >= 1.5) wet_mask *= 0.15;

    // Meshes that carry a normal (potholes, bumps) are lit by their real
    // slope; everything else is treated as flat, up-facing ground.
    bool has_relief = dot(v_normal, v_normal) > 0.25;
    vec3 geo_n = has_relief ? normalize(v_normal) : vec3(0.0, 1.0, 0.0);
    vec3 normal = geo_n;
    vec3 L = normalize(light_dir);
    vec3 specular = vec3(0.0);
    vec3 env_reflect = vec3(0.0);
    // All of the shine is scaled by the wetness, so a dry road skips the work.
    if (wet_mask > 0.0) {
        vec2 shine_uv = v_pos.xz * 0.12;
        float shiny_seed = valueNoise(shine_uv);
        float shininess = mix(0.25, 1.0, shiny_seed);

        // slightly tilt the normal so spec highlights show even with flat geometry
        float micro_n = valueNoise(shine_uv * 2.7 + vec2(1.3, -0.8)) - 0.5;
        float micro_m = valueNoise(shine_uv * 3.1 + vec2(-0.6, 2.2)) - 0.5;
        normal = normalize(geo_n + vec3(micro_n * 0.08 * wet_mask, 0.0, micro_m * 0.08 * wet_mask));
        vec3 view_dir = normalize(cam_pos - v_pos);

        float spec_power = mix(22.0, 120.0, shininess);
        float spec_boost = wet_mask * shininess;
        float spec_term = pow(max(dot(reflect(-L, normal), view_dir), 0.0), spec_power);
        specular = light_color * spec_term * (0.16 + 0.70 * spec_boost) * wet_mask;
        float fresnel = pow(1.0 - max(dot(normal, view_dir), 0.0), 5.0);
        vec3 sky_tint = mix(fog_color, light_color * (1.05 + 0.35 * sky_brightness), 0.55);
        // Wet grass and earth only gleam.  (Water on the road is a pass of its own: ``wetroad.py``.)
        float env_intensity = (0.10 + 0.16 * spec_boost) * wet_mask;
        env_reflect = sky_tint * fresnel * env_intensity;
    }
    float ndotl = clamp(dot(normal, L), 0.0, 1.0);
    if (has_relief) {
        // Same brightness as flat road where the surface is level, brighter
        // on slopes that face the sun and darker on those that face away.
        float flat_l = clamp(L.y, 0.0, 1.0);
        ndotl = clamp(flat_l + (dot(geo_n, L) - L.y) * 1.4, 0.0, 1.3);
    }

    float sun_seen = sun_visible(v_pos, geo_n);
    vec3 lit = base * (sky_lit(geo_n) + ndotl * sun_seen * light_color) + specular * sun_seen + env_reflect;

    // add twin headlights
    vec3 Hdir = normalize(headlight_dir);
    float hl = 0.0;
    vec3 pos = v_pos;
    vec3 H0 = headlight_pos0;
    vec3 H1 = headlight_pos1;
    for (int i = 0; i < 2; ++i) {
        vec3 hp = (i == 0) ? H0 : H1;
        vec3 toL = pos - hp;
        float distL = length(toL);
        if (distL < headlight_range && distL > 0.001) {
            vec3 Lh = toL / distL;
            float spot = max(dot(Lh, Hdir), 0.0);
            float att = pow(max(0.0, 1.0 - distL / headlight_range), 2.0);
            float face = max(abs(dot(vec3(0.0, 1.0, 0.0), Hdir)), 0.25);
            if (has_relief) {
                // The far wall of a hole faces the lamps and catches the
                // beam; the near wall faces away and falls into shadow.
                float toward = dot(geo_n, -Lh);
                float level = max(-Lh.y, 0.04);
                face *= clamp(1.0 + (toward - level) * 1.6, 0.0, 2.0);
            }
            hl += spot * att * face;
        }
    }
    lit += base * (HEADLAMPS * headlight_intensity * hl);

    // height grade (subtle)
    float gmin = (grade_min_y == 0.0 && grade_max_y == 0.0) ? -10.0 : grade_min_y;
    float gmax = (grade_min_y == 0.0 && grade_max_y == 0.0) ?  50.0 : grade_max_y;
    float t = clamp((v_pos.y - gmin) / max(gmax - gmin, 0.001), 0.0, 1.0);
    lit *= mix(0.96, 1.06, t);

    // snow fog rule (optional)
    float dens = fog_density;
    if (terrain_mode == 3) {
        if (wetness < 0.001) {
            dens = 0.0;      // dry snow => no fog
        } else {
            dens *= 0.5;     // wet snow => reduce fog so it is not a whiteout
        }
    }

    // clean exp2 fog toward horizon tint
    float f = fogFactor(dist, dens, v_pos.y);
    vec3  out_linear = mix(fog_color, lit, f);

    // gamma out
    vec3 outCol = pow(max(out_linear, 0.0), vec3(1.0/2.2));
    fragColor = vec4(outCol, alpha);
}
'''

vertex_shader_lit = '''
#version 330
in vec3 in_vert;
in vec3 in_normal;
in vec4 in_color;

uniform mat4 mvp;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform vec3 cam_pos;
uniform float wetness;
uniform float ambient_k;
uniform vec3  headlight_pos0;
uniform vec3  headlight_pos1;
uniform vec3  headlight_dir;
uniform float headlight_intensity;
uniform float headlight_range;

out vec4 color;
out float dist;
out vec3 v_pos;

void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);

    vec3 N = normalize(in_normal);
    vec3 L = normalize(light_dir);
    float NdotL = max(dot(N, L), 0.0);

    // slightly darker diffuse when wet
    float w = clamp(wetness, 0.0, 1.0);
    // (A lit lamp's colour comes one over: the light falling on it falls on its own colour, not on
    // that, or a brake lamp, two parts red to one of green and blue, came out pink.)
    vec3 lens = in_color.r > 1.001 ? in_color.rgb - 1.0 : in_color.rgb;
    vec3 albedo = decoded(lens) * mix(1.0, 0.85, w);
    vec3 lambert = albedo * (sky_lit(N) + 0.75 * NdotL * light_color);

    // headlights
    vec3 Hdir = normalize(headlight_dir);
    float hl = 0.0;
    vec3 H0 = headlight_pos0;
    vec3 H1 = headlight_pos1;
    for (int i = 0; i < 2; ++i) {
        vec3 hp = (i == 0) ? H0 : H1;
        vec3 toL = in_vert - hp;
        float distL = length(toL);
        if (distL < headlight_range && distL > 0.001) {
            vec3 Lh = toL / distL;
            float spot = max(dot(Lh, Hdir), 0.0);
            float att = pow(max(0.0, 1.0 - distL / headlight_range), 2.0);
            float face = max(abs(dot(N, Hdir)), 0.25);
            hl += spot * att * face;
        }
    }
    lambert += albedo * (HEADLAMPS * headlight_intensity * hl);

    vec3 V = normalize(cam_pos - in_vert);
    vec3 R = reflect(-L, N);
    float spec = pow(max(dot(V, R), 0.0), 16.0) * (0.15 + 0.25 * w);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 5.0) * (0.20 * w);

    vec3 col = lambert + (spec + fresnel) * light_color;
    // A lamp that is lit shines by itself: its colour comes one over (see ``carmodel.SIGNAL_LIT``).
    if (in_color.r > 1.001) col = max(col, in_color.rgb - 1.0);

    color = vec4(min(col, vec3(1.0)), in_color.a);  // linear color out
    dist  = length(in_vert - cam_pos);
    v_pos = in_vert;
}
'''

fragment_shader_lit = '''
#version 330
in vec4  color;   // linear lit color from VS
in float dist;
in vec3  v_pos;

uniform float wetness;
uniform float fog_density;
uniform vec3  fog_color;
uniform float noise_scale;   // >0 asphalt/gravel, <0 concrete
uniform int   terrain_mode;  // 0 none, 1 grass, 2 dirt/sand, 3 snow
uniform float rain_strength;
uniform float rain_time;
uniform float ambient_k;
uniform vec3  headlight_pos0;
uniform vec3  headlight_pos1;
uniform vec3  headlight_dir;
uniform float headlight_intensity;
uniform float headlight_range;

// Optional controls (defaults if unset)
uniform float grade_min_y;   // default: -10 if unset
uniform float grade_max_y;   // default:  50 if unset
uniform float micro_scale;   // default:  16 if unset

out vec4 fragColor;

// noise helpers
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }
float valueNoise(vec2 p){
    vec2 i=floor(p), f=fract(p);
    f=f*f*(3.0-2.0*f);
    float a=hash(i+vec2(0,0));
    float b=hash(i+vec2(1,0));
    float c=hash(i+vec2(0,1));
    float d=hash(i+vec2(1,1));
    return mix(mix(a,b,f.x), mix(c,d,f.x), f.y);
}
float fbm(vec2 p){
    float v=0.0, amp=0.6;
    for(int i=0;i<4;i++){ v+=amp*valueNoise(p); p*=2.0; amp*=0.5; }
    return v;
}

// exp2 fog with mild height bias
float fogFactor(float d, float density, float y){
    float dens = max(density, 0.0);
    float heightBias = clamp(0.20 * exp(-0.02 * max(y, 0.0)), 0.0, 0.20);
    float dd = d * (1.0 + heightBias);
    float f = exp(-dens * dens * dd * dd);
    return clamp(f, 0.0, 1.0);
}

void main() {
    vec3 col = color.rgb;
    // Where the sun is hidden, its share of the light (worked in the vertex shader) is taken away:
    // the face's own slope, from how the surface runs across the screen.
    {
        vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
        if (dot(n, cam_pos - v_pos) < 0.0) n = -n;
        float direct = 0.75 * max(dot(n, normalize(light_dir)), 0.0);
        if (direct > 0.001 && shadow_on > 0.0) {
            vec3 sky = sky_lit(n), sun = direct * light_color;
            col *= (sky + sun * sun_visible(v_pos, n)) / max(sky + sun, vec3(1e-4));
        }
    }

    // terrain texturing
    vec2 texP = v_pos.xz * 0.1;
    if (terrain_mode == 1) {           // grass
        float g = fbm(texP * 1.5);
        col *= 0.85 + 0.35 * g;
    } else if (terrain_mode == 2) {    // dirt/sand
        float g = valueNoise(texP * 8.0);
        col *= 0.92 + 0.10 * g;
    } else if (terrain_mode == 3) {    // snow
        float g = fbm(texP * 2.0);
        col = col * (0.92 + 0.08 * g) + vec3(g * 0.05);
        float w = clamp(wetness, 0.0, 1.0);
        if (w > 0.0) {
            col = mix(col, col * 0.9, w * 0.5);
            col = col / (1.0 + 0.6 * w * col);
        }
    }

    // road macro noise
    float scale = abs(noise_scale);
    if (scale > 0.0) {
        vec2 P  = v_pos.xz * scale * 0.1;
        float n = fbm(P) - 0.5;
        float amp = (noise_scale < 0.0) ? 0.30 : 0.22; // concrete stronger
        col *= 1.0 + n * amp;
        if (noise_scale < 0.0) col *= 0.92;
    }

    // Rain darkens the ground, more where water lies (see the terrain shader): no moving pattern.
    float rain = clamp(rain_strength, 0.0, 1.0);
    if (rain > 0.001) {
        float patch = valueNoise(v_pos.xz * 0.35) * 0.6 + valueNoise(v_pos.xz * 1.3 + vec2(5.1, -2.7)) * 0.4;
        col *= mix(1.0, mix(0.88, 0.70, patch), rain);
    }

    // height grade (subtle)
    float gmin = (grade_min_y == 0.0 && grade_max_y == 0.0) ? -10.0 : grade_min_y;
    float gmax = (grade_min_y == 0.0 && grade_max_y == 0.0) ?  50.0 : grade_max_y;
    float t = clamp((v_pos.y - gmin) / max(gmax - gmin, 0.001), 0.0, 1.0);
    col *= mix(0.96, 1.06, t);

    // snow fog rule (optional)
    float dens = fog_density;
    if (terrain_mode == 3) {
        if (wetness < 0.001) {
            dens = 0.0;      // dry snow => no fog
        } else {
            dens *= 0.5;     // wet snow => reduce fog so it is not a whiteout
        }
    }

    // clean exp2 fog toward horizon tint
    float f = fogFactor(dist, dens, v_pos.y);
    vec3  out_linear = mix(fog_color, col, f);

    // gamma out
    vec3 outCol = pow(max(out_linear, 0.0), vec3(1.0/2.2));
    fragColor = vec4(outCol, color.a);
}
'''

vertex_shader_2d = '''
#version 330
in vec2 in_pos;
in vec2 in_tex;
out vec2 v_tex;
void main() {
    gl_Position = vec4(in_pos * 2.0 - 1.0, 0.0, 1.0); // NDC
    v_tex = in_tex;
}
'''

fragment_shader_2d = '''
#version 330
in vec2 v_tex;
uniform sampler2D tex;
out vec4 fragColor;
void main() {
    vec4 c = texture(tex, v_tex);
    if (c.a < 0.1) discard;
    fragColor = c;
}
'''

vertex_shader_tex = '''
#version 330
in vec3 in_vert;
in vec2 in_tex;
uniform mat4 mvp;
uniform vec3 cam_pos;
out vec2 v_tex;
out float dist;
out vec3 v_pos;
void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    v_tex = in_tex;
    v_pos = in_vert;
    dist = length(in_vert - cam_pos);
}
'''

fragment_shader_tex = '''
#version 330
#define BACK_SIGN 1.0
in vec2 v_tex;
in float dist;
in vec3 v_pos;

uniform sampler2D tex;
uniform float wetness;
uniform float fog_density;
uniform vec3  fog_color;
uniform vec3  cam_pos;

uniform vec3 light_dir;
uniform vec3 light_color;
uniform float ambient_k;
uniform vec3  headlight_pos0;
uniform vec3  headlight_pos1;
uniform vec3  headlight_dir;
uniform float headlight_intensity;
uniform float headlight_range;

// Optional controls
uniform float grade_min_y;  // default: -10 if unset
uniform float grade_max_y;  // default:  50 if unset

out vec4 fragColor;

// exp2 fog with mild height bias
float fogFactor(float d, float density, float y){
    float dens = max(density, 0.0);
    float heightBias = clamp(0.20 * exp(-0.02 * max(y, 0.0)), 0.0, 0.20);
    float dd = d * (1.0 + heightBias);
    float f = exp(-dens * dens * dd * dd);
    return clamp(f, 0.0, 1.0);
}

void main() {
    vec4 s = texture(tex, v_tex);
    if (s.a < 0.1) discard;

    float w = clamp(wetness, 0.0, 1.0);
    // Seen from behind (its picture would read mirrored), a sign is bare metal:
    // dull grey, a little streaked, with the outline of its face and nothing on it.
    float handed = dFdx(v_tex.x) * dFdy(v_tex.y) - dFdy(v_tex.x) * dFdx(v_tex.y);
    if (handed * BACK_SIGN > 0.0) {
        float streak = fract(sin(floor(v_tex.x * 40.0) * 12.9898) * 43758.5453);
        s.rgb = vec3(0.56, 0.57, 0.58) * (0.94 + 0.08 * streak) * (0.9 + 0.1 * v_tex.y);
    }
    vec3 base = decoded(s.rgb) * mix(1.0, 0.88, w);

    // The sign's own face, turned towards whoever is looking at it.
    vec3 N = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
    vec3 V = normalize(cam_pos - v_pos);
    if (dot(N, V) < 0.0) N = -N;
    vec3 L = normalize(light_dir);
    float ndotl = max(dot(N, L), 0.0);
    // Sheeting is made to be read: it throws back a good share of the sky's
    // light even with the sun behind it.
    float daylight = ambient_k * 1.5 + 0.06 + 0.85 * ndotl;
    vec3 lit = base * (1.5 * sky_lit(N) + (0.06 + 0.85 * ndotl) * light_color);

    // Headlights.  A sign's face sends light straight back where it came
    // from, so it shows from several times further off than the road does,
    // and whatever angle it stands at.  Its bare back does not.
    bool front = handed * BACK_SIGN <= 0.0;
    float reach = headlight_range * (front ? 4.0 : 1.0);
    vec3 Hdir = normalize(headlight_dir);
    float hl = 0.0;
    for (int i = 0; i < 2; ++i) {
        vec3 hp = (i == 0) ? headlight_pos0 : headlight_pos1;
        vec3 toL = v_pos - hp;
        float distL = length(toL);
        if (distL < reach && distL > 0.001) {
            float spot = max(dot(toL / distL, Hdir), 0.0);
            float fall = 1.0 - distL / reach;
            hl += spot * spot * fall * fall * (front ? 0.45 : 0.5);
        }
    }
    // Headlights fill in what daylight leaves dark; they never bleach a sign already in the sun.
    float room = clamp(1.05 - daylight * dot(light_color, vec3(0.333)), 0.0, 1.0);
    lit += base * HEADLAMPS * min(headlight_intensity * hl, 1.0) * room;

    // mild height grade
    float gmin = (grade_min_y == 0.0 && grade_max_y == 0.0) ? -10.0 : grade_min_y;
    float gmax = (grade_min_y == 0.0 && grade_max_y == 0.0) ?  50.0 : grade_max_y;
    float t = clamp((v_pos.y - gmin) / max(gmax - gmin, 0.001), 0.0, 1.0);
    lit *= mix(0.97, 1.05, t);

    // clean exp2 fog toward horizon tint
    float f = fogFactor(dist, fog_density, v_pos.y);
    vec3 out_linear = mix(fog_color, lit, f);

    // gamma out
    vec3 col = pow(max(out_linear, 0.0), vec3(1.0/2.2));
    fragColor = vec4(col, s.a);
}
'''

rain_vertex_shader = '''
#version 330
in vec3 in_vert;
in vec4 in_color;

uniform mat4 mvp;
uniform vec3 cam_pos;
uniform float fade_distance;

out vec4 v_color;

void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    float dist = length(in_vert - cam_pos);
    float fade = clamp(1.0 - dist / max(fade_distance, 0.001), 0.0, 1.0);
    v_color = vec4(in_color.rgb, in_color.a * fade);
}
'''

rain_fragment_shader = '''
#version 330
in vec4 v_color;

uniform vec3 fog_color;

out vec4 fragColor;

void main() {
    if (v_color.a < 0.01) discard;
    vec3 tint = mix(fog_color, v_color.rgb, 0.35);
    fragColor = vec4(tint, v_color.a);
}
'''

puddle_vertex_shader = '''
#version 330
in vec3 in_vert;
in vec2 in_uv;
in float in_seed;

uniform mat4 mvp;

out vec2 v_uv;
out float v_seed;
out vec3 v_pos;

void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    v_uv = in_uv;
    v_seed = in_seed;
    v_pos = in_vert;
}
'''

puddle_fragment_shader = '''
#version 330
in vec2 v_uv;
in float v_seed;
in vec3 v_pos;

uniform vec3 cam_pos;
uniform vec3 fog_color;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform float sky_brightness;
uniform float wetness;
uniform float rain_strength;
uniform float time;

out vec4 fragColor;

float hash(float n) {
    return fract(sin(n) * 43758.5453);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(dot(i, vec2(127.1, 311.7)) + v_seed * 17.0);
    float b = hash(dot(i + vec2(1.0, 0.0), vec2(127.1, 311.7)) + v_seed * 17.0);
    float c = hash(dot(i + vec2(0.0, 1.0), vec2(127.1, 311.7)) + v_seed * 17.0);
    float d = hash(dot(i + vec2(1.0, 1.0), vec2(127.1, 311.7)) + v_seed * 17.0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += noise(p) * amp;
        p = p * 2.03 + vec2(37.2, 19.9);
        amp *= 0.5;
    }
    return v;
}

vec2 swirl(vec2 p, float t, float seed) {
    float speed = 0.8 + hash(seed * 11.7) * 0.6;
    vec2 q = p * 2.1 + vec2(t * speed, -t * 0.7);
    float sx = fbm(q + vec2(17.3, -9.1));
    float sy = fbm(q.yx + vec2(-13.7, 21.4));
    return vec2(sx, sy) * 0.45;
}

float puddle_height(vec2 uv, float t, float seed) {
    vec2 warp = swirl(uv, t * 0.6, seed);
    vec2 warped = uv * (2.8 + hash(seed * 5.3)) + warp;
    float base = fbm(warped + vec2(seed * 3.7, t * 0.8));
    float rip = sin((warped.x + warped.y) * 8.0 + t * 6.0);
    rip += sin((warped.x - warped.y) * 9.5 - t * 4.3);
    return base * 0.7 + rip * 0.08;
}

vec3 approximate_reflection(vec3 view_dir, vec3 normal, vec3 fog_color, float sky_brightness, float fresnel, float seed) {
    vec3 refl = reflect(-view_dir, normal);
    float horizon = clamp(refl.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky = mix(vec3(0.12, 0.15, 0.20), fog_color, clamp(0.35 + sky_brightness * 0.9, 0.0, 1.0));
    vec3 ground = mix(vec3(0.07, 0.09, 0.11), fog_color, 0.75);
    vec3 env = mix(ground, sky, horizon);
    float sparkle = fbm(refl.xz * 4.3 + vec2(seed * 2.3, sky_brightness * 2.7));
    env += sparkle * 0.12 * fresnel;
    return env;
}

void main() {
    vec2 uv = v_uv;
    float seed = v_seed * 23.0 + 3.1;
    float angle = atan(uv.y, uv.x);
    float radial = length(uv);
    float outline = fbm(uv * 3.4 + vec2(cos(angle + seed), sin(angle - seed)));
    float wobble = sin(angle * 6.0 + seed * 1.9) * 0.1;
    float rim = radial + (outline - 0.5) * 0.35 + wobble;
    float mask = 1.0 - smoothstep(0.82, 1.08, rim);
    if (mask <= 0.001) discard;

    float wet = clamp(wetness, 0.0, 1.0);
    float rain = clamp(rain_strength, 0.0, 1.0);
    float t = time * (1.1 + hash(seed * 7.7) * 0.6);

    float height = puddle_height(uv, t, seed);
    float h_dx = puddle_height(uv + vec2(0.015, 0.0), t, seed) - height;
    float h_dy = puddle_height(uv + vec2(0.0, 0.015), t, seed) - height;
    float wave_amp = 0.45 + rain * 0.55;
    vec3 normal = normalize(vec3(h_dx * wave_amp, 1.0, h_dy * wave_amp));

    vec3 view_dir = normalize(cam_pos - v_pos);
    float ndotv = clamp(dot(normal, view_dir), 0.0, 1.0);
    float fresnel = pow(1.0 - ndotv, 4.0);

    vec3 env_reflect = approximate_reflection(view_dir, normal, fog_color, sky_brightness, fresnel, seed);
    float foam = fbm(uv * 5.6 + vec2(seed * 1.7, t * 2.1));
    float micro = noise(uv * 11.0 + vec2(seed * 5.3, t * 0.9)) - 0.5;

    vec3 base_tint = mix(vec3(0.05, 0.07, 0.09), fog_color, 0.4 + 0.2 * wet);
    vec3 body = base_tint + vec3(height * 0.05 + micro * 0.03);
    float depth = clamp(1.0 - rim, 0.0, 1.0);
    body = mix(body, env_reflect, 0.55 + 0.25 * (wet + rain));

    vec3 ldir = normalize(light_dir);
    float ndotl = clamp(dot(normal, ldir), 0.0, 1.0);
    vec3 diffuse = light_color * ndotl * (0.05 + 0.25 * wet);
    float spec = pow(clamp(dot(reflect(-ldir, normal), view_dir), 0.0, 1.0), 48.0);
    vec3 specular = light_color * spec * (0.25 + 0.55 * (rain + wet));

    float ring = smoothstep(0.65, 0.95, rim) * mask;
    vec3 rim_light = mix(vec3(0.18, 0.22, 0.26), fog_color, 0.55) * ring * (0.3 + 0.5 * rain);

    float sparkle = pow(max(foam, 0.0), 4.0) * (0.08 + 0.22 * rain);
    vec3 sparkling = fog_color * sparkle;

    vec3 color = body + diffuse + specular + rim_light + sparkling;
    color = mix(color, env_reflect, fresnel * (0.35 + 0.35 * wet));
    color += fresnel * fog_color * (0.06 + 0.12 * rain);
    color = clamp(color, 0.0, 1.0);

    float alpha = mask * (0.42 + 0.35 * wet + 0.45 * rain);
    alpha += fresnel * mask * (0.3 + 0.35 * wet);
    alpha += sparkle * 0.35;
    alpha = clamp(alpha, 0.0, 0.97);

    fragColor = vec4(color, alpha * (0.8 + 0.2 * depth));
}
'''

fog_sheet_vertex_shader = '''
#version 330
in vec3 in_vert;
in vec2 in_uv;
in float in_sheet;
in float in_density;

uniform mat4 mvp;

out vec2 v_uv;
out vec3 v_world;
out float v_sheet;
out float v_density;

void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    v_uv = in_uv;
    v_world = in_vert;
    v_sheet = in_sheet;
    v_density = in_density;
}
'''

fog_sheet_fragment_shader = '''
#version 330
in vec2 v_uv;
in vec3 v_world;
in float v_sheet;
in float v_density;

uniform vec3 cam_pos;
uniform vec3 fog_color;
uniform float fog_density;
uniform float rain_strength;
uniform float time;
uniform vec3 light_dir;
uniform vec3 light_color;

out vec4 fragColor;

float hash(float n) {
    return fract(sin(n) * 43758.5453);
}

float hash(vec3 p) {
    return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453);
}

float noise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = hash(i);
    float n100 = hash(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash(i + vec3(1.0, 1.0, 1.0));

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);

    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);
    return mix(nxy0, nxy1, f.z);
}

float fbm(vec3 p) {
    float v = 0.0;
    float amp = 0.55;
    for (int i = 0; i < 4; ++i) {
        v += amp * noise(p);
        p *= 2.0;
        amp *= 0.5;
    }
    return v;
}

void main() {
    float rain = clamp(rain_strength, 0.0, 1.0);
    float base = fog_density * (1.25 + rain * 1.75);
    float seed = fract(sin(v_sheet * 37.21) * 43758.5453);

    vec3 sample_p = vec3(v_world.xz * 0.045, time * 0.25 + seed * 5.0);
    sample_p += vec3(seed * 3.1, seed * 2.3, seed * 5.7);
    float shape = fbm(sample_p);

    vec3 sweep_p = vec3(v_world.x * 0.035 + time * 0.08, v_world.z * 0.035 - time * 0.05, seed * 4.0);
    float sweep = fbm(sweep_p);

    vec3 layer_p = vec3(v_world.xz * 0.022, time * 0.12 + seed * 2.7);
    float layers = fbm(layer_p);

    float band = abs(fract((v_world.x + v_world.z) * 0.03 + time * 0.12 + seed) - 0.5);
    band = 1.0 - smoothstep(0.08, 0.42, band);

    float height_fade = smoothstep(1.25, -0.05, v_uv.y * 1.4);
    float edge = smoothstep(0.0, 0.2, v_uv.x) * (1.0 - smoothstep(0.8, 1.0, v_uv.x));
    edge *= smoothstep(0.0, 0.25, v_uv.y) * (1.0 - smoothstep(0.9, 1.0, v_uv.y));

    float density = base * v_density;
    density *= (0.55 + 0.55 * shape);
    density *= (0.55 + 0.50 * sweep);
    density *= mix(0.7, 1.35, layers);
    density *= (0.45 + 0.55 * band);
    density *= (0.35 + 0.65 * height_fade);
    float camera_dist = length(vec2(v_world.x - cam_pos.x, v_world.z - cam_pos.z));
    float proximity = clamp(camera_dist / 90.0, 0.0, 1.0);
    density *= mix(0.6 + 0.2 * rain, 1.0, proximity);
    density *= edge;

    float alpha = clamp(density * 2.4, 0.0, 0.88);
    if (alpha < 0.01) {
        discard;
    }

    vec3 tint = mix(fog_color, fog_color * (0.75 + 0.35 * layers), 0.55);
    tint += fog_color * (0.06 + 0.10 * rain) * band;

    vec3 V = normalize(cam_pos - v_world);
    vec3 L = normalize(light_dir);
    float dotVL = dot(V, L);
    float scatter = pow(max(dotVL, 0.0), 8.0) * 0.4;
    tint += light_color * scatter;

    fragColor = vec4(clamp(tint, 0.0, 1.0), alpha);
}
'''

vertex_shader_sky = '''
#version 330
in vec3 in_vert;
uniform mat4 mvp;
out vec3 v_view_dir;
void main() {
    v_view_dir = in_vert;  // assume in_vert is world-space direction from camera
    vec4 pos = mvp * vec4(in_vert * 1000.0, 1.0);  // scale large for far clip
    gl_Position = pos.xyww;  // force depth to 1.0 (far plane)
}
'''

fragment_shader_sky = '''
#version 330
in vec3 v_view_dir;
uniform vec3 light_dir;
uniform float time;
uniform float seed;
// The day's own sky (see sim/sky.py): its colours as light, its clouds, moon and stars.
uniform vec3 day_zenith;
uniform vec3 day_horizon;
uniform vec3 tw_warm;
uniform vec3 tw_band;
uniform vec3 tw_cool;
uniform float cloud_cover;
uniform float cloud_scale;
uniform float cloud_soft;
uniform float cirrus;
uniform vec2 cloud_wind;
uniform float star_amount;
uniform float milky;
uniform float sky_glow;
uniform float moon_phase;
uniform float fog_density;
uniform vec3 fog_toward;       // the haze's colour looking towards the sun
uniform vec3 fog_away;         // ...and away from it
uniform float fog_layer;         // m of fog above the eye
const float FOG_REACH = 1500.0;  // m: as far as the land is drawn
out vec4 fragColor;

vec3 hash3(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// Stars: the sky cut into cells, a star in some of them.  A few hashes for a
// pixel of night sky; many dim stars and a few bright ones, each with its own
// colour and twinkle, and more of them along the Milky Way.
vec3 stars(vec3 d, float amount, float show) {
    vec3 a = abs(d);
    vec2 uv; float face;
    if (a.x >= a.y && a.x >= a.z) { uv = d.yz / a.x; face = d.x > 0.0 ? 0.0 : 1.0; }
    else if (a.y >= a.z)          { uv = d.xz / a.y; face = d.y > 0.0 ? 2.0 : 3.0; }
    else                          { uv = d.xy / a.z; face = d.z > 0.0 ? 4.0 : 5.0; }
    vec2 g = uv * 70.0;
    vec2 cell = floor(g);
    vec3 h = hash3(vec3(cell, face * 57.0 + seed * 91.0));
    float band = exp(-18.0 * pow(dot(d, normalize(vec3(0.42, 0.34, 0.84))), 2.0)) * milky;
    float chance = amount * amount * 0.13 + band * 0.30;
    if (h.z >= chance) return vec3(0.0);
    float mag = pow(fract(h.z / chance * 7.31 + h.x), 5.0);      // most are faint
    if (mag < 1.0 - show * 1.2) return vec3(0.0);                // the brightest come out first at dusk
    float r = length(fract(g) - (0.15 + 0.7 * h.xy));
    // Never smaller than a pixel, whatever the size of the picture.
    float size = max(mix(0.030, 0.085, mag), 0.75 * length(fwidth(g)));
    float twinkle = 0.78 + 0.22 * sin(time * (2.0 + 3.0 * h.y) + h.x * 40.0);
    vec3 tint = mix(vec3(0.75, 0.85, 1.0), vec3(1.0, 0.86, 0.70), h.y * h.y);
    return tint * smoothstep(size, size * 0.3, r) * (0.38 + 0.90 * mag) * twinkle * show;
}

// Clouds: flat layers of drifting noise far overhead, a few octaves of 2D
// value noise for a pixel of sky and nothing else.
float cloudHash(vec2 p) {
    p = fract(p * vec2(0.1031, 0.1030));
    p += dot(p, p.yx + 33.33);
    return fract((p.x + p.y) * p.x);
}

float cloudNoise(vec2 x) {
    vec2 i = floor(x);
    vec2 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(cloudHash(i), cloudHash(i + vec2(1, 0)), f.x),
               mix(cloudHash(i + vec2(0, 1)), cloudHash(i + vec2(1, 1)), f.x), f.y);
}

vec3 getSkyColor(vec3 d, float deck) {
    float sunDot = dot(d, light_dir);
    float moonDot = dot(d, -light_dir);  // moon opposite sun
    float height = max(d.y, 0.0);
    float sunHeight = light_dir.y;

    float dayFac = smoothstep(-0.1, 0.1, sunHeight);
    float twilightFac = smoothstep(0.0, 0.2, 0.2 - abs(sunHeight + 0.1)) * (1.0 - dayFac);
    float nightFac = 1.0 - dayFac - twilightFac;

    // Towards the sun or away from it, round the horizon: sunrise and sunset
    // are warm on the sun's side only, dusky pink and blue opposite.
    float toward = 0.5 + 0.5 * dot(normalize(d.xz + vec2(1e-5)), normalize(light_dir.xz + vec2(1e-5)));
    float glow = toward * toward;

    // Day: blue, the horizon warming round a low sun.
    float lowSun = 1.0 - smoothstep(0.0, 0.35, sunHeight);
    vec3 lowHorizon = mix(mix(day_horizon, tw_band, 0.4), mix(tw_warm, vec3(1.0, 0.85, 0.6), 0.45), glow);
    vec3 dayColor = mix(mix(day_horizon, lowHorizon, lowSun * 0.8), day_zenith * mix(1.0, 0.75, lowSun), pow(height, 0.5));

    // Twilight: the day's own colour deepening to red where the sun went
    // down, a band of it above, the cool side opposite, deep blue overhead;
    // all of it fading as the sun sinks further.
    vec3 warm = mix(tw_warm * vec3(1.0, 0.62, 0.45), tw_warm, smoothstep(-0.2, 0.05, sunHeight));
    vec3 twColor = mix(mix(tw_cool, warm, glow), mix(tw_cool * 0.55, tw_band, glow * 0.9), smoothstep(0.03, 0.32, height));
    twColor = mix(twColor, vec3(0.012, 0.022, 0.095), smoothstep(0.10, 0.65, height));
    twColor *= mix(0.25, 1.0, smoothstep(-0.28, 0.0, sunHeight));

    // Night: near black, a little paler low down, and the glow of a town if there is one.
    vec3 nightColor = mix(vec3(0.010, 0.012, 0.022), vec3(0.002, 0.003, 0.010), sqrt(height));
    nightColor *= 0.6 + 0.9 * moon_phase;

    vec3 color = dayColor * dayFac + twColor * twilightFac + nightColor * nightFac;
    color += vec3(0.085, 0.055, 0.030) * sky_glow * pow(1.0 - height, 5.0) * (nightFac + 0.4 * twilightFac);
    // Under a full deck of cloud none of that colour gets through: grey it.
    color = mix(color, vec3(dot(color, vec3(0.30, 0.55, 0.15))) * vec3(0.94, 0.97, 1.03), deck * 0.85);

    // The sun: white high up, orange going down, with its glare round it.
    vec3 sunColor = mix(mix(tw_warm, vec3(1.0, 0.5, 0.2), 0.5), vec3(1.0, 0.97, 0.90), smoothstep(0.0, 0.35, sunHeight));
    float sunUp = smoothstep(-0.06, 0.02, sunHeight) * (1.0 - deck);
    float sunNear = max(sunDot, 0.0);
    color += sunColor * sunUp * (2.0 * smoothstep(0.998, 0.9995, sunDot) + 0.30 * pow(sunNear, 48.0) + 0.10 * pow(sunNear, 6.0));

    float dark = nightFac + twilightFac * smoothstep(0.0, -0.25, sunHeight);
    if (dark > 0.01) {
        // The moon, at its phase, and the stars it and the town's glow leave to see.
        // The moon: a small sharp disc, lit on one side as its phase has it
        // (its dark side is only sky), with its seas faintly marked, and a
        // little glow round it.
        float moonNear = max(moonDot, 0.0);
        float onMoon = 0.0;
        if (moon_phase > 0.01 && moonDot > 0.999) {
            vec3 m = -light_dir;
            float lean = 0.6 + seed;                              // which way the crescent tips
            vec3 flat_x = normalize(cross(vec3(0.0, 1.0, 0.0), m));
            vec3 flat_y = cross(m, flat_x);
            vec3 across = flat_x * cos(lean) + flat_y * sin(lean);
            vec2 q = vec2(dot(d, across), dot(d, cross(m, across))) / 0.0215;   // 1 at the rim: 1.2 degrees
            float r = length(q);
            float edge = 1.5 * fwidth(r) + 0.01;
            onMoon = 1.0 - smoothstep(1.0 - edge, 1.0, r);
            float lit = smoothstep(-edge, edge, q.x - (1.0 - 2.0 * moon_phase) * sqrt(max(1.0 - q.y * q.y, 0.0)));
            float seas = 0.80 + 0.20 * smoothstep(0.35, 0.65, cloudNoise(q * 1.7 + seed * 7.0));
            vec3 face = vec3(0.92, 0.90, 0.82) * seas * (1.0 - 0.25 * r * r);
            color = mix(color, face, onMoon * lit * dark);
        }
        color += vec3(0.5, 0.55, 0.65) * 0.035 * moon_phase * pow(moonNear, 400.0) * dark;
        float show = dark * (1.0 - 0.75 * sky_glow * pow(1.0 - height, 3.0)) * (1.0 - onMoon);
        if (star_amount > 0.005) {
            color += stars(d, star_amount * (1.0 - 0.35 * moon_phase), show);
            float band = exp(-18.0 * pow(dot(d, normalize(vec3(0.42, 0.34, 0.84))), 2.0)) * milky;
            color += vec3(0.010, 0.011, 0.016) * band * show;
        }
    }
    return color;
}

vec3 addClouds(vec3 color, vec3 d, float deck) {
    if (d.y <= 0.015 || (cloud_cover <= 0.001 && cirrus <= 0.001)) return color;
    float sunHeight = light_dir.y;
    float toward = 0.5 + 0.5 * dot(normalize(d.xz + vec2(1e-5)), normalize(light_dir.xz + vec2(1e-5)));
    float glow = pow(toward, 2.0);
    // The light on them: white by day, the sunset's own colours when the sun
    // is low (they go on catching it after the ground is in shadow), then a
    // little moonlight.
    float lowSun = (1.0 - smoothstep(0.0, 0.30, sunHeight)) * (1.0 - deck);
    float level = mix(0.022 + 0.03 * moon_phase, 1.0, smoothstep(-0.26, 0.02, sunHeight));
    float night = 1.0 - smoothstep(-0.30, -0.10, sunHeight);
    vec3 lit = mix(vec3(1.0), mix(tw_band, tw_warm * 1.25, glow) * 1.15, lowSun);
    lit = mix(lit, vec3(0.55, 0.62, 0.80), night) * level + vec3(0.050, 0.034, 0.020) * sky_glow * night;
    vec3 shade = mix(vec3(0.62, 0.66, 0.74), vec3(0.42, 0.44, 0.50), cloud_cover);
    shade = mix(shade, tw_cool * 0.55, lowSun * 0.7 * (1.0 - night)) * level;

    // High streaks, thin enough to see the sky through.
    if (cirrus > 0.001) {
        vec2 cu = d.xz / (d.y + 0.06) * 0.55 + cloud_wind * time * 0.004 + vec2(seed * 3.0, seed * 29.0);
        cu = vec2(cu.x * 0.8 + cu.y * 0.6, (cu.y * 0.8 - cu.x * 0.6) * 3.6);     // drawn out one way
        float cn = cloudNoise(cu) * 0.65 + cloudNoise(cu * 2.7 + 5.0) * 0.35;
        float wisp = smoothstep(0.50, 0.92, cn) * cirrus * 0.6 * smoothstep(0.015, 0.20, d.y);
        color = mix(color, lit, wisp);
    }
    if (cloud_cover <= 0.001) return color;
    // Where this view ray meets the cloud layer.
    vec2 uv = d.xz / (d.y + 0.10) * 1.4 * cloud_scale + cloud_wind * time * 0.012 + vec2(seed * 17.0, seed * 5.0);
    float n = cloudNoise(uv) * 0.55
            + cloudNoise(uv * 2.3 + cloud_wind * time * 0.006) * 0.30
            + cloudNoise(uv * 5.1 - cloud_wind * time * 0.004) * 0.15;
    float edge = 1.0 - cloud_cover;
    float density = smoothstep(edge, edge + cloud_soft, n);
    // Thin out towards the horizon, where the layer is seen edge-on through haze.
    density *= smoothstep(0.015, 0.16, d.y);
    float thick = smoothstep(edge + 0.05, edge + 0.5, n);
    vec3 cloud = mix(lit, shade, thick * 0.8);
    // Silver lining: thin cloud near the sun shines.
    vec3 sunColor = mix(tw_warm, vec3(1.0, 0.97, 0.90), smoothstep(0.0, 0.35, sunHeight));
    cloud += sunColor * 0.30 * pow(max(dot(d, light_dir), 0.0), 8.0) * (1.0 - thick) * smoothstep(-0.12, 0.05, sunHeight);
    return mix(color, cloud, density * 0.92);
}

// The same haze that fades the land fades the sky: all of it at the horizon,
// where the view runs through the fog for good, less looking up out of it.
vec3 addFog(vec3 color, vec3 d) {
    float dist = min(fog_layer / max(d.y, 0.001), FOG_REACH);
    float dens = max(fog_density, 0.0);
    float f = exp(-dens * dens * dist * dist);
    float toward = 0.5 + 0.5 * dot(normalize(d.xz + vec2(1e-5)), normalize(light_dir.xz + vec2(1e-5)));
    return mix(mix(fog_away, fog_toward, toward * toward), color, clamp(f, 0.0, 1.0));
}

void main() {
    vec3 d = normalize(v_view_dir);
    float deck = smoothstep(0.75, 1.0, cloud_cover);
    vec3 color = addFog(addClouds(getSkyColor(d, deck), d, deck), d);
    fragColor = vec4(pow(max(color, 0.0), vec3(1.0 / 2.2)), 1.0);  // gamma
}
'''

def create_shaders(ctx):
    try:
        prog = ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)
        prog_lit = ctx.program(vertex_shader=vertex_shader_lit, fragment_shader=fragment_shader_lit)
        prog2d = ctx.program(vertex_shader=vertex_shader_2d, fragment_shader=fragment_shader_2d)
        prog_tex = ctx.program(vertex_shader=vertex_shader_tex, fragment_shader=fragment_shader_tex)
        prog_rain = ctx.program(vertex_shader=rain_vertex_shader, fragment_shader=rain_fragment_shader)
        prog_puddle = ctx.program(vertex_shader=puddle_vertex_shader, fragment_shader=puddle_fragment_shader)
        prog_fog = ctx.program(vertex_shader=fog_sheet_vertex_shader, fragment_shader=fog_sheet_fragment_shader)
        prog_sky = ctx.program(vertex_shader=vertex_shader_sky, fragment_shader=fragment_shader_sky)
        print("Shaders compiled successfully")
        renderer = str(ctx.info.get("GL_RENDERER", ""))
        if "llvmpipe" in renderer or "softpipe" in renderer:
            print(
                "WARNING: OpenGL is running in software (" + renderer + "); expect a very low frame rate. "
                "Under Wayland, try SDL_VIDEODRIVER=wayland."
            )
        return prog, prog2d, prog_lit, prog_tex, prog_rain, prog_puddle, prog_fog, prog_sky
    except Exception as e:
        print(f"Shader compilation error: {e}")


fragment_shader, vertex_shader_lit, fragment_shader_lit, fragment_shader_tex = (
    with_light(fragment_shader), with_light(vertex_shader_lit), with_light(fragment_shader_lit), with_light(fragment_shader_tex))

# Both the ground's shader and the lit one receive the sun's shadows (``shadows.py``).
from .shadows import GLSL as _SHADOW_GLSL  # noqa: E402

fragment_shader = fragment_shader.replace("out vec4 fragColor;\n", "out vec4 fragColor;\n" + _SHADOW_GLSL, 1)
fragment_shader_lit = fragment_shader_lit.replace(
    "out vec4 fragColor;\n", "out vec4 fragColor;\nuniform vec3 light_dir;\nuniform vec3 light_color;\nuniform vec3 cam_pos;\n"
    + _SHADOW_GLSL, 1)
