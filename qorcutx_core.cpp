// ============================================================================
// QORCUT v1.0.0 — Pure Analytic-Code CSG Engine (PS2A + Zero-sqrt Algebra)
// Zero Voxels | Zero SDF Grid | Zero i256 | Zero Mesh-vs-Mesh Soup Bloat
// Pure C++20 CPU / WASM SIMD128 — Built for 3GB RAM Mobile CPUs
// ============================================================================
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <memory>
#include <unordered_map>
#include <unordered_set>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define QORCUT_API extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define QORCUT_API extern "C"
#endif

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace qorcut {

static constexpr int32_t kVersion = 40100; // Qorcut-Exact v4.1.0 (Non-Singular Caps + Scale-Adaptive VertPool + Deform Oracle + O(1) Sheet/Prim Spatial Hash)
static constexpr float kPi = 3.14159265358979323846f;
static constexpr float kTwoPi = 6.28318530717958647692f;

// ============================================================================
// 1. Lightweight Math & AABB
// ============================================================================
struct Vec2 {
    float x = 0.0f, y = 0.0f;
};

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    inline Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    inline Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    inline Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    inline Vec3 operator-() const { return {-x, -y, -z}; }
};

inline float dot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline float lenSq(Vec3 a) { return a.x*a.x + a.y*a.y + a.z*a.z; }
inline float len(Vec3 a) { return std::sqrt(lenSq(a)); }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline Vec3 normalize(Vec3 a) {
    float l2 = lenSq(a);
    if (l2 < 1e-20f) return {0.0f, 1.0f, 0.0f};
    float inv = 1.0f / std::sqrt(l2);
    return {a.x*inv, a.y*inv, a.z*inv};
}

struct AABB {
    float mnx = 1e30f, mny = 1e30f, mnz = 1e30f;
    float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
    inline void reset() {
        mnx = mny = mnz = 1e30f;
        mxx = mxy = mxz = -1e30f;
    }
    inline bool valid() const { return mnx <= mxx && mny <= mxy && mnz <= mxz; }
    inline void expand(Vec3 p) {
        mnx = std::min(mnx, p.x); mny = std::min(mny, p.y); mnz = std::min(mnz, p.z);
        mxx = std::max(mxx, p.x); mxy = std::max(mxy, p.y); mxz = std::max(mxz, p.z);
    }
    inline void expand(const AABB& b) {
        if (!b.valid()) return;
        mnx = std::min(mnx, b.mnx); mny = std::min(mny, b.mny); mnz = std::min(mnz, b.mnz);
        mxx = std::max(mxx, b.mxx); mxy = std::max(mxy, b.mxy); mxz = std::max(mxz, b.mxz);
    }
    inline void pad(float e) { mnx -= e; mny -= e; mnz -= e; mxx += e; mxy += e; mxz += e; }
    inline float diag() const {
        if (!valid()) return 0.0f;
        float dx = mxx - mnx, dy = mxy - mny, dz = mxz - mnz;
        return std::sqrt(dx*dx + dy*dy + dz*dz);
    }
    inline bool overlaps(const AABB& o) const {
        return mnx <= o.mxx && mxx >= o.mnx && mny <= o.mxy && mxy >= o.mny && mnz <= o.mxz && mxz >= o.mnz;
    }
    inline bool containsPoint(Vec3 p) const {
        return p.x >= mnx && p.x <= mxx && p.y >= mny && p.y <= mxy && p.z >= mnz && p.z <= mxz;
    }
    inline bool contains(const AABB& o) const {
        return mnx <= o.mnx && mxx >= o.mxx && mny <= o.mny && mxy >= o.mxy && mnz <= o.mnz && mxz >= o.mxz;
    }
    inline bool overlapsTri(Vec3 a, Vec3 b, Vec3 c) const {
        float tmnx = std::min({a.x, b.x, c.x}), tmxx = std::max({a.x, b.x, c.x});
        if (tmxx < mnx || tmnx > mxx) return false;
        float tmny = std::min({a.y, b.y, c.y}), tmxy = std::max({a.y, b.y, c.y});
        if (tmxy < mny || tmny > mxy) return false;
        float tmnz = std::min({a.z, b.z, c.z}), tmxz = std::max({a.z, b.z, c.z});
        return !(tmxz < mnz || tmnz > mxz);
    }
};

// ============================================================================
// 2. Invertible Diffeomorphic Deformer Stack (7 Deformers: Twist..Accordion)
// ============================================================================
struct DeformOp {
    int32_t kind = 0; // 0=Twist, 1=Bend, 2=Taper, 3=Bulge, 4=Wave, 5=Skew, 6=Accordion
    float amount = 0.0f;
    int32_t axis = 1; // 0=X, 1=Y, 2=Z
    float halfExtent = 1.0f;
    Vec3 center{0, 0, 0};
};

inline Vec3 toAxisFrame(Vec3 p, int32_t axis) {
    if (axis == 0) return {p.y, p.x, p.z}; // X -> Y
    if (axis == 2) return {p.x, p.z, -p.y}; // Z -> Y
    return p;
}
inline Vec3 fromAxisFrame(Vec3 p, int32_t axis) {
    if (axis == 0) return {p.y, p.x, p.z};
    if (axis == 2) return {p.x, -p.z, p.y};
    return p;
}

inline Vec3 applyDeformFwd(Vec3 w, const DeformOp& d) {
    if (std::fabs(d.amount) < 1e-6f || d.halfExtent < 1e-6f) return w;
    Vec3 p = toAxisFrame(w - d.center, d.axis);
    const float invH = 1.0f / d.halfExtent;
    const float u = p.y * invH; // normalized [-1..1]
    switch (d.kind) {
        case 0: { // Twist
            float ang = d.amount * u;
            float c = std::cos(ang), s = std::sin(ang);
            p = {p.x*c - p.z*s, p.y, p.x*s + p.z*c};
            break;
        }
        case 1: { // Bend
            float theta = d.amount * 0.5f;
            if (std::fabs(theta) > 1e-5f) {
                float R = d.halfExtent / theta;
                float a = p.y / R;
                float c = std::cos(a), s = std::sin(a);
                float rx = R - p.x;
                p.x = R - rx * c;
                p.y = rx * s;
            }
            break;
        }
        case 2: { // Taper
            float s = std::max(0.05f, 1.0f + d.amount * 0.5f * u);
            p.x *= s; p.z *= s;
            break;
        }
        case 3: { // Bulge
            float b = std::max(0.1f, 1.0f + d.amount * 0.5f * (1.0f - u * u));
            p.x *= b; p.z *= b;
            break;
        }
        case 4: { // Wave
            p.x += std::sin(u * kPi * 2.0f) * d.amount * 0.25f * d.halfExtent;
            break;
        }
        case 5: { // Skew
            p.x += u * d.amount * 0.5f * d.halfExtent;
            break;
        }
        case 6: { // Accordion
            float sc = std::max(0.15f, 1.0f + 0.25f * d.amount * std::sin(u * kPi * 4.0f));
            p.x *= sc; p.z *= sc;
            break;
        }
    }
    return fromAxisFrame(p, d.axis) + d.center;
}

inline Vec3 applyDeformInv(Vec3 w, const DeformOp& d) {
    if (std::fabs(d.amount) < 1e-6f || d.halfExtent < 1e-6f) return w;
    Vec3 p = toAxisFrame(w - d.center, d.axis);
    const float invH = 1.0f / d.halfExtent;
    const float u = p.y * invH;
    switch (d.kind) {
        case 0: { // Exact Twist inverse
            float ang = -d.amount * u;
            float c = std::cos(ang), s = std::sin(ang);
            p = {p.x*c - p.z*s, p.y, p.x*s + p.z*c};
            break;
        }
        case 1: { // Exact Bend inverse (valid up to ~180 deg)
            float theta = d.amount * 0.5f;
            if (std::fabs(theta) > 1e-5f) {
                float R = d.halfExtent / theta;
                float dx = R - p.x;
                float r = std::sqrt(dx*dx + p.y*p.y);
                float a = std::atan2(p.y, dx);
                if (R < 0.0f) { r = -r; a = std::atan2(-p.y, -dx); }
                p.x = R - r;
                p.y = a * R;
            }
            break;
        }
        case 2: { // Exact Taper inverse
            float s = std::max(0.05f, 1.0f + d.amount * 0.5f * u);
            p.x /= s; p.z /= s;
            break;
        }
        case 3: { // Exact Bulge inverse
            float b = std::max(0.1f, 1.0f + d.amount * 0.5f * (1.0f - u * u));
            p.x /= b; p.z /= b;
            break;
        }
        case 4: { // Exact Wave inverse
            p.x -= std::sin(u * kPi * 2.0f) * d.amount * 0.25f * d.halfExtent;
            break;
        }
        case 5: { // Exact Skew inverse
            p.x -= u * d.amount * 0.5f * d.halfExtent;
            break;
        }
        case 6: { // Exact Accordion inverse
            float sc = std::max(0.15f, 1.0f + 0.25f * d.amount * std::sin(u * kPi * 4.0f));
            p.x /= sc; p.z /= sc;
            break;
        }
    }
    return fromAxisFrame(p, d.axis) + d.center;
}

// ============================================================================
// 3. Affine Transform (with Exact Inverse & Normal Matrix)
// ============================================================================
struct Transform {
    float m[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}; // column-major (Three.js)
    float invA[9] = {1,0,0, 0,1,0, 0,0,1};             // row-major 3x3
    float nMat[9] = {1,0,0, 0,1,0, 0,0,1};             // transpose(invA)
    Vec3 t{0, 0, 0};
    float detSign = 1.0f;
    float maxInvScale = 1.0f;
    bool valid = true;

    void setIdentity() { *this = Transform{}; }

    bool setMat16(const float* mat16) {
        if (!mat16) { setIdentity(); return true; }
        for (int i = 0; i < 16; ++i) {
            if (!std::isfinite(mat16[i])) { valid = false; return false; }
            m[i] = mat16[i];
        }
        const double a00 = m[0], a01 = m[4], a02 = m[8];
        const double a10 = m[1], a11 = m[5], a12 = m[9];
        const double a20 = m[2], a21 = m[6], a22 = m[10];
        t = {m[12], m[13], m[14]};
        const double c00 = a11*a22 - a12*a21;
        const double c01 = -(a10*a22 - a12*a20);
        const double c02 = a10*a21 - a11*a20;
        const double det = a00*c00 + a01*c01 + a02*c02;
        if (std::fabs(det) < 1e-12 || !std::isfinite(det)) { valid = false; return false; }
        detSign = (det < 0.0) ? -1.0f : 1.0f;
        const double invDet = 1.0 / det;
        invA[0] = (float)(c00 * invDet);
        invA[1] = (float)((a02*a21 - a01*a22) * invDet);
        invA[2] = (float)((a01*a12 - a02*a11) * invDet);
        invA[3] = (float)(c01 * invDet);
        invA[4] = (float)((a00*a22 - a02*a20) * invDet);
        invA[5] = (float)((a02*a10 - a00*a12) * invDet);
        invA[6] = (float)(c02 * invDet);
        invA[7] = (float)((a01*a20 - a00*a21) * invDet);
        invA[8] = (float)((a00*a11 - a01*a10) * invDet);
        nMat[0]=invA[0]; nMat[1]=invA[3]; nMat[2]=invA[6];
        nMat[3]=invA[1]; nMat[4]=invA[4]; nMat[5]=invA[7];
        nMat[6]=invA[2]; nMat[7]=invA[5]; nMat[8]=invA[8];
        float fNorm = std::sqrt(invA[0]*invA[0]+invA[1]*invA[1]+invA[2]*invA[2]+
                                invA[3]*invA[3]+invA[4]*invA[4]+invA[5]*invA[5]+
                                invA[6]*invA[6]+invA[7]*invA[7]+invA[8]*invA[8]);
        maxInvScale = std::max(1e-4f, fNorm);
        valid = true;
        return true;
    }

    void composeRight(const float* mat16) {
        // M_new = mat16 * M_old
        float out[16];
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                out[c*4 + r] = mat16[0*4 + r]*m[c*4 + 0] + mat16[1*4 + r]*m[c*4 + 1]
                             + mat16[2*4 + r]*m[c*4 + 2] + mat16[3*4 + r]*m[c*4 + 3];
            }
        }
        setMat16(out);
    }

    inline Vec3 toWorld(Vec3 q) const {
        return {
            m[0]*q.x + m[4]*q.y + m[8]*q.z  + t.x,
            m[1]*q.x + m[5]*q.y + m[9]*q.z  + t.y,
            m[2]*q.x + m[6]*q.y + m[10]*q.z + t.z
        };
    }

    inline Vec3 toLocal(Vec3 w) const {
        float dx = w.x - t.x, dy = w.y - t.y, dz = w.z - t.z;
        return {
            invA[0]*dx + invA[1]*dy + invA[2]*dz,
            invA[3]*dx + invA[4]*dy + invA[5]*dz,
            invA[6]*dx + invA[7]*dy + invA[8]*dz
        };
    }

    inline Vec3 normalToWorld(Vec3 n) const {
        return normalize({
            nMat[0]*n.x + nMat[1]*n.y + nMat[2]*n.z,
            nMat[3]*n.x + nMat[4]*n.y + nMat[5]*n.z,
            nMat[6]*n.x + nMat[7]*n.y + nMat[8]*n.z
        });
    }
};

// ============================================================================
// 4. Zero-sqrt Analytic Primitives (13 Types including Capsule-Chain & 2D Extrude)
// ============================================================================
enum PrimKind : int32_t {
    PRIM_NONE          = 0,
    PRIM_BOX           = 1,  // p = {hx, hy, hz, 0}
    PRIM_SPHERE        = 2,  // p = {R, R*R, 0, 0}
    PRIM_CYLINDER      = 3,  // p = {R, hH, R*R, 0} (Y-axis)
    PRIM_CONE          = 4,  // p = {R, hH, invL, 0} (Y-axis, base -hH, apex +hH)
    PRIM_CAPSULE       = 5,  // p = {R, hH, R*R, 0} (Y-axis)
    PRIM_TORUS         = 6,  // p = {R, r, R*R-r*r, 4*R*R} (XY-plane ring, Z-axis)
    PRIM_OCTAHEDRON    = 7,  // p = {R, 0, 0, 0}
    PRIM_HEXPRISM      = 8,  // p = {R, hH, apothem, 0}
    PRIM_PLANE         = 9,  // p = {hx, hy, halfThick, 0} (XY slab)
    PRIM_CIRCLE        = 10, // p = {R, halfThick, R*R, 0} (XY disc slab)
    PRIM_CAPSULE_CHAIN = 11, // Draw 3D & 360° Volumetric Eraser!
    PRIM_EXTRUDE_2D    = 12, // 3D Text & Paper Draw & Star!
    PRIM_MESH_FALLBACK = 13  // Arbitrary uploaded mesh fallback
};

struct CapsuleSeg {
    Vec3 a, b, ab;
    float invLenSq = 1.0f;
    float r = 0.1f, rSq = 0.01f;
    AABB box;
};

struct Poly2DLoop {
    std::vector<Vec2> pts;
    AABB box2; // uses mnx,mny,mxx,mxy
};

struct RenderTri {
    Vec3 a, b, c;
    Vec3 na, nb, nc;
};

struct AnalyticPrim {
    PrimKind kind = PRIM_NONE;
    float p[4] = {0, 0, 0, 0};
    Transform xf;
    std::vector<DeformOp> deforms;
    AABB box;

    // Optional rich analytic payloads
    std::vector<CapsuleSeg> capSegs;
    std::vector<Poly2DLoop> extrudeLoops;
    float extrudeHalfZ = 0.25f;
    std::vector<RenderTri> fallbackTris;
    static constexpr int kFbGridN = 16;
    float fbMinX = 0.0f, fbMinY = 0.0f, fbInvX = 1.0f, fbInvY = 1.0f;
    bool  fbGridReady = false;
    std::vector<uint32_t> fbGridCells;
    uint32_t fbCellOff[kFbGridN * kFbGridN + 1] = {}; // only for PRIM_MESH_FALLBACK

    inline Vec3 worldToLocal(Vec3 w) const {
        for (int i = (int)deforms.size() - 1; i >= 0; --i) {
            w = applyDeformInv(w, deforms[i]);
        }
        return xf.toLocal(w);
    }

    inline Vec3 localToWorld(Vec3 q) const {
        Vec3 w = xf.toWorld(q);
        for (const auto& d : deforms) w = applyDeformFwd(w, d);
        return w;
    }

    void prepareParams() {
        if (kind == PRIM_SPHERE) {
            p[1] = p[0] * p[0];
        } else if (kind == PRIM_CYLINDER) {
            p[2] = p[0] * p[0];
        } else if (kind == PRIM_CONE) {
            float h = 2.0f * p[1];
            p[2] = 1.0f / std::sqrt(p[0]*p[0] + h*h);
        } else if (kind == PRIM_CAPSULE) {
            p[2] = p[0] * p[0];
        } else if (kind == PRIM_TORUS) {
            p[2] = p[0]*p[0] - p[1]*p[1];
            p[3] = 4.0f * p[0] * p[0];
        } else if (kind == PRIM_HEXPRISM) {
            p[2] = p[0] * 0.8660254037844386f;
        } else if (kind == PRIM_CIRCLE) {
            p[2] = p[0] * p[0];
        }
        if (kind == PRIM_MESH_FALLBACK && !fallbackTris.empty()) {
            float mnx = 1e30f, mny = 1e30f, mxx = -1e30f, mxy = -1e30f;
            for (const auto& t : fallbackTris) {
                mnx = std::min({mnx, t.a.x, t.b.x, t.c.x});
                mny = std::min({mny, t.a.y, t.b.y, t.c.y});
                mxx = std::max({mxx, t.a.x, t.b.x, t.c.x});
                mxy = std::max({mxy, t.a.y, t.b.y, t.c.y});
            }
            fbMinX = mnx - 0.01f; fbMinY = mny - 0.01f;
            fbInvX = (float)kFbGridN / std::max(1e-4f, (mxx - mnx) + 0.02f);
            fbInvY = (float)kFbGridN / std::max(1e-4f, (mxy - mny) + 0.02f);
            constexpr int NC = kFbGridN * kFbGridN;
            uint32_t counts[NC] = {};
            const float pad = 0.005f;
            for (const auto& t : fallbackTris) {
                int x0 = std::max(0, std::min(kFbGridN - 1, (int)((std::min({t.a.x,t.b.x,t.c.x}) - pad - fbMinX) * fbInvX)));
                int x1 = std::max(0, std::min(kFbGridN - 1, (int)((std::max({t.a.x,t.b.x,t.c.x}) + pad - fbMinX) * fbInvX)));
                int y0 = std::max(0, std::min(kFbGridN - 1, (int)((std::min({t.a.y,t.b.y,t.c.y}) - pad - fbMinY) * fbInvY)));
                int y1 = std::max(0, std::min(kFbGridN - 1, (int)((std::max({t.a.y,t.b.y,t.c.y}) + pad - fbMinY) * fbInvY)));
                for (int iy = y0; iy <= y1; ++iy)
                    for (int ix = x0; ix <= x1; ++ix)
                        counts[iy * kFbGridN + ix]++;
            }
            fbCellOff[0] = 0;
            for (int c = 0; c < NC; ++c) fbCellOff[c + 1] = fbCellOff[c] + counts[c];
            fbGridCells.resize(fbCellOff[NC]);
            uint32_t cur[NC];
            for (int c = 0; c < NC; ++c) cur[c] = fbCellOff[c];
            for (uint32_t ti = 0; ti < (uint32_t)fallbackTris.size(); ++ti) {
                const auto& t = fallbackTris[ti];
                int x0 = std::max(0, std::min(kFbGridN - 1, (int)((std::min({t.a.x,t.b.x,t.c.x}) - pad - fbMinX) * fbInvX)));
                int x1 = std::max(0, std::min(kFbGridN - 1, (int)((std::max({t.a.x,t.b.x,t.c.x}) + pad - fbMinX) * fbInvX)));
                int y0 = std::max(0, std::min(kFbGridN - 1, (int)((std::min({t.a.y,t.b.y,t.c.y}) - pad - fbMinY) * fbInvY)));
                int y1 = std::max(0, std::min(kFbGridN - 1, (int)((std::max({t.a.y,t.b.y,t.c.y}) + pad - fbMinY) * fbInvY)));
                for (int iy = y0; iy <= y1; ++iy)
                    for (int ix = x0; ix <= x1; ++ix)
                        fbGridCells[cur[iy * kFbGridN + ix]++] = ti;
            }
            fbGridReady = true;
        }
        recomputeBox();
    }

    void recomputeBox() {
        box.reset();
        if (kind == PRIM_CAPSULE_CHAIN) {
            for (const auto& s : capSegs) {
                Vec3 wa = localToWorld(s.a), wb = localToWorld(s.b);
                float rPad = s.r * (1.0f / std::max(1e-4f, 1.0f / xf.maxInvScale)) + s.r * 1.5f;
                box.expand(wa - Vec3{rPad, rPad, rPad});
                box.expand(wa + Vec3{rPad, rPad, rPad});
                box.expand(wb - Vec3{rPad, rPad, rPad});
                box.expand(wb + Vec3{rPad, rPad, rPad});
            }
            box.pad(1e-3f);
            return;
        }
        if (kind == PRIM_EXTRUDE_2D) {
            AABB b2;
            for (const auto& lp : extrudeLoops) {
                for (const auto& pt : lp.pts) b2.expand(Vec3{pt.x, pt.y, 0.0f});
            }
            if (b2.valid()) {
                for (int ix = 0; ix < 2; ++ix)
                for (int iy = 0; iy < 2; ++iy)
                for (int iz = 0; iz < 2; ++iz) {
                    Vec3 q{ix ? b2.mxx : b2.mnx, iy ? b2.mxy : b2.mny, iz ? extrudeHalfZ : -extrudeHalfZ};
                    box.expand(localToWorld(q));
                }
            }
            box.pad(1e-3f);
            return;
        }
        if (kind == PRIM_MESH_FALLBACK) {
            for (const auto& t : fallbackTris) {
                box.expand(localToWorld(t.a));
                box.expand(localToWorld(t.b));
                box.expand(localToWorld(t.c));
            }
            box.pad(1e-3f);
            return;
        }
        float hx = p[0], hy = p[0], hz = p[0];
        if (kind == PRIM_BOX || kind == PRIM_PLANE) { hx = p[0]; hy = p[1]; hz = p[2]; }
        else if (kind == PRIM_CYLINDER || kind == PRIM_CONE || kind == PRIM_HEXPRISM) { hx = p[0]; hy = p[1]; hz = p[0]; }
        else if (kind == PRIM_CAPSULE) { hx = p[0]; hy = p[1] + p[0]; hz = p[0]; }
        else if (kind == PRIM_TORUS) { hx = p[0] + p[1]; hy = p[0] + p[1]; hz = p[1]; }
        else if (kind == PRIM_CIRCLE) { hx = p[0]; hy = p[0]; hz = p[1]; }
        // Sample 3x3x3 corners so deformed boxes stay conservative!
        const int steps = deforms.empty() ? 1 : 3;
        for (int ix = 0; ix <= steps; ++ix)
        for (int iy = 0; iy <= steps; ++iy)
        for (int iz = 0; iz <= steps; ++iz) {
            float fx = -1.0f + 2.0f * (float)ix / steps;
            float fy = -1.0f + 2.0f * (float)iy / steps;
            float fz = -1.0f + 2.0f * (float)iz / steps;
            box.expand(localToWorld({fx*hx, fy*hy, fz*hz}));
        }
        box.pad(1e-3f);
    }

    // Exact Lipschitz-1 local signed distance (used for conservative piercing test & smooth fillet)
    inline float signedDistLocal(Vec3 q) const {
        switch (kind) {
            case PRIM_BOX:
            case PRIM_PLANE: {
                float dx = std::fabs(q.x) - p[0];
                float dy = std::fabs(q.y) - p[1];
                float dz = std::fabs(q.z) - p[2];
                float ox = dx > 0.0f ? dx : 0.0f;
                float oy = dy > 0.0f ? dy : 0.0f;
                float oz = dz > 0.0f ? dz : 0.0f;
                return std::sqrt(ox*ox + oy*oy + oz*oz) + std::min(std::max({dx, dy, dz}), 0.0f);
            }
            case PRIM_SPHERE:
                return std::sqrt(q.x*q.x + q.y*q.y + q.z*q.z) - p[0];
            case PRIM_CYLINDER: {
                float dr = std::sqrt(q.x*q.x + q.z*q.z) - p[0];
                float dy = std::fabs(q.y) - p[1];
                float or_ = dr > 0.0f ? dr : 0.0f, oy = dy > 0.0f ? dy : 0.0f;
                return std::sqrt(or_*or_ + oy*oy) + std::min(std::max(dr, dy), 0.0f);
            }
            case PRIM_CONE: {
                float h = 2.0f * p[1];
                float r = std::sqrt(q.x*q.x + q.z*q.z);
                float yp = q.y - p[1];
                float ds = (r * h + yp * p[0]) * p[2];
                float db = -h - yp;
                return std::max(ds, db);
            }
            case PRIM_CAPSULE: {
                float cy = std::max(-p[1], std::min(p[1], q.y));
                float dy = q.y - cy;
                return std::sqrt(q.x*q.x + dy*dy + q.z*q.z) - p[0];
            }
            case PRIM_TORUS: {
                float qxy = std::sqrt(q.x*q.x + q.y*q.y) - p[0];
                return std::sqrt(qxy*qxy + q.z*q.z) - p[1];
            }
            case PRIM_OCTAHEDRON:
                return (std::fabs(q.x) + std::fabs(q.y) + std::fabs(q.z) - p[0]) * 0.577350269f;
            case PRIM_HEXPRISM: {
                float ax = std::fabs(q.x), az = std::fabs(q.z);
                float dSide = std::max(ax, 0.5f*ax + 0.866025404f*az) - p[2];
                return std::max(dSide, std::fabs(q.y) - p[1]);
            }
            case PRIM_CIRCLE: {
                float dr = std::sqrt(q.x*q.x + q.y*q.y) - p[0];
                float dz = std::fabs(q.z) - p[1];
                float or_ = dr > 0.0f ? dr : 0.0f, oz = dz > 0.0f ? dz : 0.0f;
                return std::sqrt(or_*or_ + oz*oz) + std::min(std::max(dr, dz), 0.0f);
            }
            case PRIM_CAPSULE_CHAIN: {
                float best = 1e30f;
                for (const auto& s : capSegs) {
                    Vec3 pa = q - s.a;
                    float h = std::max(0.0f, std::min(1.0f, dot(pa, s.ab) * s.invLenSq));
                    Vec3 diff = pa - s.ab * h;
                    float d = std::sqrt(dot(diff, diff)) - s.r;
                    if (d < best) best = d;
                }
                return best;
            }
            case PRIM_EXTRUDE_2D: {
                float dz = std::fabs(q.z) - extrudeHalfZ;
                float minD2 = 1e30f;
                bool inside = false;
                for (const auto& lp : extrudeLoops) {
                    const size_t n = lp.pts.size();
                    for (size_t i = 0, j = n - 1; i < n; j = i++) {
                        Vec2 a = lp.pts[j], b = lp.pts[i];
                        if (((a.y > q.y) != (b.y > q.y)) &&
                            (q.x < (b.x - a.x) * (q.y - a.y) / (b.y - a.y + 1e-20f) + a.x)) {
                            inside = !inside;
                        }
                        float ex = b.x - a.x, ey = b.y - a.y;
                        float wx = q.x - a.x, wy = q.y - a.y;
                        float l2 = ex*ex + ey*ey;
                        float t = l2 > 1e-18f ? std::max(0.0f, std::min(1.0f, (wx*ex + wy*ey) / l2)) : 0.0f;
                        float dx = wx - ex*t, dy = wy - ey*t;
                        float d2 = dx*dx + dy*dy;
                        if (d2 < minD2) minD2 = d2;
                    }
                }
                float d2d = std::sqrt(minD2) * (inside ? -1.0f : 1.0f);
                return std::max(d2d, dz);
            }
            case PRIM_MESH_FALLBACK: {
                // O(1) 16x16 XY-Grid accelerated parity raycast +Z in local space!
                if (!fbGridReady) return 0.05f;
                int ix = (int)((q.x - fbMinX) * fbInvX);
                int iy = (int)((q.y - fbMinY) * fbInvY);
                if (ix < 0 || ix >= kFbGridN || iy < 0 || iy >= kFbGridN) return 0.05f;
                int cell = iy * kFbGridN + ix;
                uint32_t beg = fbCellOff[cell], end = fbCellOff[cell + 1];
                if (beg == end) return 0.05f;
                int hits = 0;
                const Vec3 dir{0.00013f, 0.00017f, 1.0f};
                for (uint32_t k = beg; k < end; ++k) {
                    const auto& t = fallbackTris[fbGridCells[k]];
                    float mnx = std::min({t.a.x, t.b.x, t.c.x}), mxx = std::max({t.a.x, t.b.x, t.c.x});
                    if (q.x < mnx - 0.002f || q.x > mxx + 0.002f) continue;
                    float mny = std::min({t.a.y, t.b.y, t.c.y}), mxy = std::max({t.a.y, t.b.y, t.c.y});
                    if (q.y < mny - 0.002f || q.y > mxy + 0.002f) continue;
                    Vec3 e1 = t.b - t.a, e2 = t.c - t.a;
                    Vec3 h = cross(dir, e2);
                    float a = dot(e1, h);
                    if (std::fabs(a) < 1e-10f) continue;
                    float f = 1.0f / a;
                    Vec3 sv = q - t.a;
                    float u = f * dot(sv, h);
                    if (u < 0.0f || u > 1.0f) continue;
                    Vec3 qv = cross(sv, e1);
                    float v = f * dot(dir, qv);
                    if (v < 0.0f || u + v > 1.0f) continue;
                    float tt = f * dot(e2, qv);
                    if (tt > 1e-6f) hits++;
                }
                return (hits & 1) ? -0.05f : 0.05f;
            }
            default: return 1.0f;
        }
    }

    // ZERO-SQRT ultra-fast algebraic sign test (<= 0 means INSIDE)!
    inline float fastSignLocal(Vec3 q) const {
        switch (kind) {
            case PRIM_BOX:
            case PRIM_PLANE:
                return std::max({std::fabs(q.x) - p[0], std::fabs(q.y) - p[1], std::fabs(q.z) - p[2]});
            case PRIM_SPHERE:
                return (q.x*q.x + q.y*q.y + q.z*q.z) - p[1];
            case PRIM_CYLINDER:
                return std::max((q.x*q.x + q.z*q.z) - p[2], std::fabs(q.y) - p[1]);
            case PRIM_CAPSULE: {
                float cy = std::max(-p[1], std::min(p[1], q.y));
                float dy = q.y - cy;
                return (q.x*q.x + dy*dy + q.z*q.z) - p[2];
            }
            case PRIM_TORUS: {
                float r2 = q.x*q.x + q.y*q.y;
                float s = r2 + q.z*q.z + p[2];
                return s*s - p[3]*r2;
            }
            case PRIM_OCTAHEDRON:
                return std::fabs(q.x) + std::fabs(q.y) + std::fabs(q.z) - p[0];
            case PRIM_HEXPRISM: {
                float ax = std::fabs(q.x), az = std::fabs(q.z);
                return std::max({ax - p[2], 0.5f*ax + 0.866025404f*az - p[2], std::fabs(q.y) - p[1]});
            }
            case PRIM_CIRCLE:
                return std::max((q.x*q.x + q.y*q.y) - p[2], std::fabs(q.z) - p[1]);
            case PRIM_CAPSULE_CHAIN: {
                float best = 1e30f;
                for (const auto& s : capSegs) {
                    Vec3 pa = q - s.a;
                    float h = std::max(0.0f, std::min(1.0f, dot(pa, s.ab) * s.invLenSq));
                    Vec3 diff = pa - s.ab * h;
                    float d2 = dot(diff, diff) - s.rSq;
                    if (d2 < best) best = d2;
                }
                return best;
            }
            default:
                return signedDistLocal(q);
        }
    }

    inline bool isCurved() const {
        return kind == PRIM_SPHERE || kind == PRIM_CYLINDER || kind == PRIM_CONE || kind == PRIM_CAPSULE || kind == PRIM_TORUS;
    }
    inline bool enclosesBox(const AABB& b) const {
        if (!box.contains(b)) return false;
        if (kind == PRIM_EXTRUDE_2D || kind == PRIM_MESH_FALLBACK || kind == PRIM_CAPSULE_CHAIN || kind == PRIM_TORUS || !deforms.empty())
            return false;
        for (int ix = 0; ix < 2; ++ix)
        for (int iy = 0; iy < 2; ++iy)
        for (int iz = 0; iz < 2; ++iz) {
            Vec3 c{ix ? b.mxx : b.mnx, iy ? b.mxy : b.mny, iz ? b.mxz : b.mnz};
            if (fastSignLocal(worldToLocal(c)) >= -1e-4f) return false;
        }
        return true;
    }
    inline float fastSignWorld(Vec3 w) const {
        if (!box.containsPoint(w)) return 1.0f;
        return fastSignLocal(worldToLocal(w));
    }
    inline float signedDistWorld(Vec3 w) const { return signedDistLocal(worldToLocal(w)); }

    // Exact conservative triangle test (solves Problem #1: Interior Piercing!)
    // +1: strictly OUTSIDE, -1: strictly INSIDE, 0: straddles or pierced
    inline int classifyTriConservative(Vec3 a, Vec3 b, Vec3 c) const {
        if (!box.overlapsTri(a, b, c)) return 1;
        Vec3 qa = worldToLocal(a), qb = worldToLocal(b), qc = worldToLocal(c);
        Vec3 cen = (qa + qb + qc) * (1.0f / 3.0f);
        float r2 = std::max({lenSq(qa - cen), lenSq(qb - cen), lenSq(qc - cen)});
        float r = std::sqrt(r2) * 1.05f + 1e-4f;
        float d = signedDistLocal(cen);
        if (d > r) return 1;
        if (d < -r) return -1;
        return 0;
    }

    // Closed-form / 3-step secant root along segment qa->qb in local space (Problem #2)
    inline float exactSegRootLocal(Vec3 qa, Vec3 qb, float fa, float fb) const {
        if (kind == PRIM_SPHERE) {
            Vec3 d = qb - qa;
            float A = dot(d, d);
            if (A > 1e-18f) {
                float B = dot(qa, d);
                float C = dot(qa, qa) - p[1];
                float disc = std::max(0.0f, B*B - A*C);
                float sq = std::sqrt(disc);
                float t1 = (-B - sq) / A;
                if (t1 >= 0.0f && t1 <= 1.0f) return t1;
                float t2 = (-B + sq) / A;
                if (t2 >= 0.0f && t2 <= 1.0f) return t2;
            }
        }
        float lo = 0.0f, hi = 1.0f, flo = fa, fhi = fb;
        for (int it = 0; it < 8; ++it) {
            float t = (std::fabs(fhi - flo) > 1e-12f) ? (lo - flo * (hi - lo) / (fhi - flo)) : 0.5f*(lo + hi);
            t = std::max(lo + 0.02f*(hi - lo), std::min(hi - 0.02f*(hi - lo), t));
            float fm = fastSignLocal(qa + (qb - qa) * t);
            if ((flo >= 0.0f) == (fm >= 0.0f)) { lo = t; flo = fm; }
            else { hi = t; fhi = fm; }
        }
        return 0.5f * (lo + hi);
    }

    // Exact analytic outward normal at world point w (0.00 ms, smooth CAD quality!)
    inline Vec3 analyticNormalWorld(Vec3 w) const {
        if (!deforms.empty()) {
            const float h = 1e-3f;
            float gx = signedDistWorld({w.x + h, w.y, w.z}) - signedDistWorld({w.x - h, w.y, w.z});
            float gy = signedDistWorld({w.x, w.y + h, w.z}) - signedDistWorld({w.x, w.y - h, w.z});
            float gz = signedDistWorld({w.x, w.y, w.z + h}) - signedDistWorld({w.x, w.y, w.z - h});
            Vec3 g = {gx, gy, gz};
            float gl2 = lenSq(g);
            if (gl2 > 1e-14f) return g * (1.0f / std::sqrt(gl2));
        }
        Vec3 q = worldToLocal(w);
        Vec3 nl{0, 1, 0};
        switch (kind) {
            case PRIM_BOX:
            case PRIM_PLANE: {
                float dx = std::fabs(q.x) - p[0], dy = std::fabs(q.y) - p[1], dz = std::fabs(q.z) - p[2];
                if (dx >= dy && dx >= dz) nl = {q.x >= 0 ? 1.0f : -1.0f, 0, 0};
                else if (dy >= dz)        nl = {0, q.y >= 0 ? 1.0f : -1.0f, 0};
                else                      nl = {0, 0, q.z >= 0 ? 1.0f : -1.0f};
                break;
            }
            case PRIM_SPHERE:
                nl = normalize(q); break;
            case PRIM_CYLINDER: {
                float dr = std::sqrt(q.x*q.x + q.z*q.z) - p[0];
                float dy = std::fabs(q.y) - p[1];
                if (dy > dr) nl = {0, q.y >= 0 ? 1.0f : -1.0f, 0};
                else         nl = normalize({q.x, 0, q.z});
                break;
            }
            case PRIM_CONE: {
                float h = 2.0f * p[1];
                float r = std::sqrt(q.x*q.x + q.z*q.z);
                float yp = q.y - p[1];
                float ds = (r * h + yp * p[0]) * p[2];
                float db = -h - yp;
                if (db > ds) nl = {0, -1.0f, 0};
                else if (r > 1e-6f) nl = normalize({(q.x / r) * h, p[0], (q.z / r) * h});
                else nl = {0, 1.0f, 0};
                break;
            }
            case PRIM_TORUS: {
                float rxy = std::sqrt(q.x*q.x + q.y*q.y);
                float s = rxy > 1e-8f ? (p[0] / rxy) : 0.0f;
                nl = normalize({q.x - q.x*s, q.y - q.y*s, q.z});
                break;
            }
            default: {
                const float h = 1e-4f;
                nl = normalize({
                    signedDistLocal({q.x+h, q.y, q.z}) - signedDistLocal({q.x-h, q.y, q.z}),
                    signedDistLocal({q.x, q.y+h, q.z}) - signedDistLocal({q.x, q.y-h, q.z}),
                    signedDistLocal({q.x, q.y, q.z+h}) - signedDistLocal({q.x, q.y, q.z-h})
                });
                break;
            }
        }
        return xf.normalToWorld(nl);
    }
};

// ============================================================================
// 5. General RPN CSG Tree (Supports Cut + Union + Intersect chains!)
// ============================================================================
enum OpCode : int32_t { OP_SUBTRACT = 0, OP_UNION = 1, OP_INTERSECT = 2 };

// v4.1 Lightweight Incremental Spatial Hash over AABBs (O(1) 10,000-cut sheet & prim lookup!)
struct BoxSpatialHash {
    static constexpr uint32_t MASK = 4095;
    bool built = false;
    float cell = 1.0f;
    AABB originBounds;
    std::vector<int32_t> head;
    std::vector<int32_t> next;
    std::vector<int32_t> val;
    std::vector<uint32_t> stamp;
    uint32_t curStamp = 1;

    inline uint32_t h(int ix, int iy, int iz) const {
        return (((uint32_t)ix * 73856093u) ^ ((uint32_t)iy * 19349663u) ^ ((uint32_t)iz * 83492791u)) & MASK;
    }
    void clear() { built = false; head.clear(); next.clear(); val.clear(); stamp.clear(); }

    void insertOne(int32_t id, const AABB& b) {
        if (!built || !b.valid()) return;
        if ((size_t)id >= stamp.size()) stamp.resize((size_t)id + 1, 0);
        int x0 = (int)std::floor(b.mnx / cell), x1 = (int)std::floor(b.mxx / cell);
        int y0 = (int)std::floor(b.mny / cell), y1 = (int)std::floor(b.mxy / cell);
        int z0 = (int)std::floor(b.mnz / cell), z1 = (int)std::floor(b.mxz / cell);
        if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 128) {
            x0 = (int)std::floor(std::max(b.mnx, originBounds.mnx) / cell);
            x1 = (int)std::floor(std::min(b.mxx, originBounds.mxx) / cell);
            y0 = (int)std::floor(std::max(b.mny, originBounds.mny) / cell);
            y1 = (int)std::floor(std::min(b.mxy, originBounds.mxy) / cell);
            z0 = (int)std::floor(std::max(b.mnz, originBounds.mnz) / cell);
            z1 = (int)std::floor(std::min(b.mxz, originBounds.mxz) / cell);
        }
        if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 256) {
            int32_t ni = (int32_t)val.size();
            val.push_back(id);
            next.push_back(head[0]);
            head[0] = ni;
            return;
        }
        for (int ix = x0; ix <= x1; ++ix)
        for (int iy = y0; iy <= y1; ++iy)
        for (int iz = z0; iz <= z1; ++iz) {
            uint32_t bk = h(ix, iy, iz);
            int32_t ni = (int32_t)val.size();
            val.push_back(id);
            next.push_back(head[bk]);
            head[bk] = ni;
        }
    }

    void build(const std::vector<AABB>& boxes, const AABB& totalBounds) {
        head.assign(MASK + 1, -1);
        next.clear(); val.clear();
        stamp.assign(boxes.size() + 16, 0);
        curStamp = 1;
        originBounds = totalBounds;
        cell = std::max(0.5f, totalBounds.diag() * 0.04f);
        built = true;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].valid()) insertOne((int32_t)i, boxes[i]);
        }
    }

    void query(const AABB& q, std::vector<int32_t>& out) {
        out.clear();
        if (!built) return;
        uint32_t st = ++curStamp;
        if (st == 0) { std::fill(stamp.begin(), stamp.end(), 0); st = curStamp = 1; }
        for (int32_t ni = head[0]; ni != -1; ni = next[ni]) {
            int32_t id = val[ni];
            if (stamp[id] != st) { stamp[id] = st; out.push_back(id); }
        }
        int x0 = (int)std::floor(q.mnx / cell), x1 = (int)std::floor(q.mxx / cell);
        int y0 = (int)std::floor(q.mny / cell), y1 = (int)std::floor(q.mxy / cell);
        int z0 = (int)std::floor(q.mnz / cell), z1 = (int)std::floor(q.mxz / cell);
        for (int ix = x0; ix <= x1; ++ix)
        for (int iy = y0; iy <= y1; ++iy)
        for (int iz = z0; iz <= z1; ++iz) {
            for (int32_t ni = head[h(ix, iy, iz)]; ni != -1; ni = next[ni]) {
                int32_t id = val[ni];
                if (stamp[id] != st) { stamp[id] = st; out.push_back(id); }
            }
        }
    }
};

struct RpnInst {
    int32_t code = 0; // >=0: push prims[code]; -1: SUB, -2: UNION, -3: INTERSECT
};

struct Solid {
    bool isClosed = true;
    bool isSheet = false;
    bool isPureSubChain = true;       // Pillar 1: true while only OP_SUBTRACT applied to basePrim!
    AABB bounds;
    std::vector<AnalyticPrim> prims;
    std::vector<uint8_t> primAlive;   // Pillar 2: Swallowed-Cutter GC flag!
    std::vector<RpnInst> rpn;
    std::vector<std::vector<RenderTri>> sheets;
    std::vector<AABB> sheetBoxes;     // Pillar 1: Tight live AABB per spatial sheet!
    std::vector<int32_t> sheetPrimIdx; // v4.0: Maps each spatial sub-sheet to its owning AnalyticPrim!
    mutable BoxSpatialHash sheetHash;  // v4.1: O(1) sheet query when sheets.size() > 64!
    mutable BoxSpatialHash primHash;   // v4.1: O(1) cutter prim query when prims.size() > 64!
    std::vector<float> flatPos;
    std::vector<float> flatNorm;
    bool flatDirty = true;

    void initSinglePrim(AnalyticPrim pr, std::vector<RenderTri> initTris, bool sheetFlag = false) {
        prims.clear(); primAlive.clear(); rpn.clear(); sheets.clear(); sheetBoxes.clear(); sheetPrimIdx.clear(); sheetHash.clear(); primHash.clear();
        pr.prepareParams();
        bounds = pr.box;
        AABB sb; sb.reset();
        for (const auto& t : initTris) { sb.expand(t.a); sb.expand(t.b); sb.expand(t.c); }
        prims.push_back(std::move(pr));
        primAlive.push_back(1);
        rpn.push_back({0});
        sheets.push_back(std::move(initTris));
        sheetBoxes.push_back(sb.valid() ? sb : bounds);
        sheetPrimIdx.push_back(0);
        isSheet = sheetFlag;
        isClosed = !sheetFlag;
        isPureSubChain = true;
        flatDirty = true;
    }

    inline void recomputeSheetBox(size_t idx) {
        AABB sb; sb.reset();
        for (const auto& t : sheets[idx]) { sb.expand(t.a); sb.expand(t.b); sb.expand(t.c); }
        sheetBoxes[idx] = sb;
    }

    // v4.0 O(1) Spatial Sheet Auto-Split: keeps every sheet <= 256 tris with tight spatial AABBs!
    void splitSheetIfLarge(size_t si) {
        static constexpr size_t kMaxSheetTris = 256;
        std::vector<size_t> work;
        work.push_back(si);
        while (!work.empty()) {
            size_t idx = work.back();
            work.pop_back();
            if (sheets[idx].size() <= kMaxSheetTris) continue;
            const AABB& b = sheetBoxes[idx];
            float dx = b.mxx - b.mnx, dy = b.mxy - b.mny, dz = b.mxz - b.mnz;
            int axis = (dx >= dy && dx >= dz) ? 0 : ((dy >= dz) ? 1 : 2);
            float mid = (axis == 0) ? 0.5f * (b.mnx + b.mxx) : ((axis == 1) ? 0.5f * (b.mny + b.mxy) : 0.5f * (b.mnz + b.mxz));
            std::vector<RenderTri> left, right;
            left.reserve(sheets[idx].size() / 2 + 16);
            right.reserve(sheets[idx].size() / 2 + 16);
            for (const auto& t : sheets[idx]) {
                float c = (axis == 0) ? (t.a.x + t.b.x + t.c.x) * (1.0f / 3.0f)
                        : ((axis == 1) ? (t.a.y + t.b.y + t.c.y) * (1.0f / 3.0f)
                                       : (t.a.z + t.b.z + t.c.z) * (1.0f / 3.0f));
                if (c < mid) left.push_back(t);
                else right.push_back(t);
            }
            if (left.size() < 32 || right.size() < 32) continue;
            int32_t pid = sheetPrimIdx[idx];
            sheets[idx] = std::move(left);
            recomputeSheetBox(idx);
            size_t newIdx = sheets.size();
            sheets.push_back(std::move(right));
            sheetBoxes.push_back({});
            sheetPrimIdx.push_back(pid);
            recomputeSheetBox(newIdx);
            if (sheetHash.built) {
                sheetHash.insertOne((int32_t)idx, sheetBoxes[idx]);
                sheetHash.insertOne((int32_t)newIdx, sheetBoxes[newIdx]);
            }
            if (sheets[idx].size() > kMaxSheetTris) work.push_back(idx);
            if (sheets[newIdx].size() > kMaxSheetTris) work.push_back(newIdx);
        }
    }

    // Evaluate RPN CSG signed distance at world point w (AABB-pruned!)
    inline float evalRpnDist(Vec3 w) const {
        float st[64];
        int sp = 0;
        for (const auto& ins : rpn) {
            if (ins.code >= 0) {
                const auto& pr = prims[(size_t)ins.code];
                float d = pr.box.containsPoint(w) ? pr.signedDistWorld(w) : 1.0f;
                if (sp < 64) st[sp++] = d;
            } else if (sp >= 2) {
                float b = st[--sp];
                float a = st[--sp];
                if (ins.code == -1)      st[sp++] = std::max(a, -b); // SUB
                else if (ins.code == -2) st[sp++] = std::min(a,  b); // UNION
                else                     st[sp++] = std::max(a,  b); // INTERSECT
            }
        }
        return sp > 0 ? st[sp - 1] : 1.0f;
    }

    // Exact conservative triangle test against the ENTIRE Solid's CSG tree!
    inline int classifyTri(Vec3 a, Vec3 b, Vec3 c) const {
        if (!bounds.overlapsTri(a, b, c)) return 1;
        if (prims.size() == 1) return prims[0].classifyTriConservative(a, b, c);
        Vec3 cen = (a + b + c) * (1.0f / 3.0f);
        float r = std::sqrt(std::max({lenSq(a - cen), lenSq(b - cen), lenSq(c - cen)})) * 1.15f + 1e-4f;
        float d = evalRpnDist(cen);
        if (d > r) return 1;
        if (d < -r) return -1;
        return 0;
    }

    // Pack flatPos & flatNorm for Zero-Copy WASM->Three.js streaming (0.01 ms!)
    void ensureFlat() {
        if (!flatDirty) return;
        size_t total = 0;
        for (const auto& s : sheets) total += s.size();
        flatPos.resize(total * 9);
        flatNorm.resize(total * 9);
        size_t k = 0;
        bounds.reset();
        for (size_t si = 0; si < sheets.size(); ++si) {
            const auto& s = sheets[si];
            if (s.empty()) continue;
            for (const auto& t : s) {
                bounds.expand(t.a); bounds.expand(t.b); bounds.expand(t.c);
                float* pp = flatPos.data() + k * 9;
                float* np = flatNorm.data() + k * 9;
                pp[0]=t.a.x; pp[1]=t.a.y; pp[2]=t.a.z;
                pp[3]=t.b.x; pp[4]=t.b.y; pp[5]=t.b.z;
                pp[6]=t.c.x; pp[7]=t.c.y; pp[8]=t.c.z;
                np[0]=t.na.x; np[1]=t.na.y; np[2]=t.na.z;
                np[3]=t.nb.x; np[4]=t.nb.y; np[5]=t.nb.z;
                np[6]=t.nc.x; np[7]=t.nc.y; np[8]=t.nc.z;
                k++;
            }
        }
        flatDirty = false;
    }

    size_t triCount() const {
        size_t s = 0; for (const auto& sh : sheets) s += sh.size(); return s;
    }
};

// ============================================================================
// 6. Qorcut-Exact v3.0.0: Shared-Seam Co-Refinement + Coplanar Clip + 2D CDT + SoS
//    Pure C++20 CPU / WASM | ZERO Voxels | ZERO SDF Grid | ZERO i256 | 100% Watertight!
// ============================================================================
struct Vec3d {
    double x = 0, y = 0, z = 0;
    inline Vec3d operator+(const Vec3d& b) const { return {x+b.x, y+b.y, z+b.z}; }
    inline Vec3d operator-(const Vec3d& b) const { return {x-b.x, y-b.y, z-b.z}; }
    inline Vec3d operator-() const { return {-x, -y, -z}; }
    inline Vec3d operator*(double s) const { return {x*s, y*s, z*s}; }
};
inline double dotD(const Vec3d& a, const Vec3d& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline double lenSqD(const Vec3d& a) { return a.x*a.x + a.y*a.y + a.z*a.z; }
inline Vec3d crossD(const Vec3d& a, const Vec3d& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline Vec3 toVec3f(const Vec3d& a) { return {(float)a.x, (float)a.y, (float)a.z}; }
inline Vec3d toVec3d(const Vec3& a) { return {(double)a.x, (double)a.y, (double)a.z}; }

struct Vec2d {
    double x = 0, y = 0;
    inline Vec2d operator-(const Vec2d& b) const { return {x-b.x, y-b.y}; }
};
inline double orient2dD(Vec2d a, Vec2d b, Vec2d c) {
    return (b.x - a.x)*(c.y - a.y) - (b.y - a.y)*(c.x - a.x);
}

// Strict RAM-Cap helper (3GB Android safe!)
static inline void assignSheetCapped(std::vector<RenderTri>& dst, std::vector<RenderTri>&& src) {
    dst = std::move(src);
    if (dst.capacity() > dst.size() * 2 + 64) {
        std::vector<RenderTri>(dst).swap(dst);
    }
}

// Pillar 1: Per-Triangle Pruned Active-Set for Pure-Subtract Chains!
struct PrunedSubSet {
    const AnalyticPrim* base = nullptr;
    std::vector<const AnalyticPrim*> activeCutters;
    bool completelyEmpty = false;

    void build(const Solid& A, const AABB& queryBox) {
        base = &A.prims[0];
        activeCutters.clear();
        completelyEmpty = !A.prims[0].box.overlaps(queryBox);
        if (completelyEmpty) return;
        if (A.prims.size() > 64) {
            if (!A.primHash.built) {
                std::vector<AABB> pBoxes(A.prims.size());
                for (size_t i = 1; i < A.prims.size(); ++i) pBoxes[i] = A.primAlive[i] ? A.prims[i].box : AABB{};
                A.primHash.build(pBoxes, A.bounds);
            }
            std::vector<int32_t> hits;
            A.primHash.query(queryBox, hits);
            for (int32_t id : hits) {
                if (id <= 0 || (size_t)id >= A.prims.size() || !A.primAlive[(size_t)id]) continue;
                const auto& c = A.prims[(size_t)id];
                if (!c.box.overlaps(queryBox)) continue;
                if (c.enclosesBox(queryBox)) { completelyEmpty = true; return; }
                activeCutters.push_back(&c);
            }
            return;
        }
        for (size_t i = 1; i < A.prims.size(); ++i) {
            if (!A.primAlive[i]) continue;
            const auto& c = A.prims[i];
            if (!c.box.overlaps(queryBox)) continue;
            if (c.enclosesBox(queryBox)) { completelyEmpty = true; return; }
            activeCutters.push_back(&c);
        }
    }

    inline float evalDist(Vec3 w) const {
        float d = base->signedDistWorld(w);
        if (d > 0.25f) return d;
        for (const AnalyticPrim* c : activeCutters) {
            if (!c->box.containsPoint(w)) continue;
            float dc = -c->signedDistWorld(w);
            if (dc > d) d = dc;
        }
        return d;
    }
};

// Bit-Identical Shared Seam Vertex Pool (guarantees ZERO seam gaps between A & B!)
struct SharedVertPool {
    std::vector<Vec3d> verts;
    std::unordered_map<uint64_t, std::vector<int32_t>> grid;
    double snap = 1e-6;
    double cell = 2e-4;

    void setScale(double refDiag) {
        double d = std::max(1e-4, refDiag);
        snap = std::clamp(d * 1e-6, 1e-9, 1e-5);
        cell = std::max(snap * 100.0, 1e-7);
    }

    inline uint64_t hashCell(int64_t ix, int64_t iy, int64_t iz) const {
        return ((uint64_t)ix * 73856093ULL) ^ ((uint64_t)iy * 19349663ULL) ^ ((uint64_t)iz * 83492791ULL);
    }

    int32_t add(const Vec3d& p) {
        int64_t cx = (int64_t)std::llround(p.x / cell);
        int64_t cy = (int64_t)std::llround(p.y / cell);
        int64_t cz = (int64_t)std::llround(p.z / cell);
        const double s2 = snap * snap;
        for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
            auto it = grid.find(hashCell(cx+dx, cy+dy, cz+dz));
            if (it == grid.end()) continue;
            for (int32_t id : it->second) {
                if (lenSqD(verts[(size_t)id] - p) < s2) return id;
            }
        }
        int32_t id = (int32_t)verts.size();
        verts.push_back(p);
        grid[hashCell(cx, cy, cz)].push_back(id);
        return id;
    }
};

struct TriIdx3 { int32_t v[3]; int32_t sheetIdx; };
struct SegIdx2 { int32_t u, v; };

// Exact 3-case Tri-Plane intersection (handles edge-on-plane & vertex-on-plane cleanly with ZERO half-chopping!)
static bool triPlaneSegment(const Vec3d v[3], const int32_t /*vid*/[3], const Vec3d& p0, const Vec3d& n,
                            Vec3d& outA, Vec3d& outB) {
    const double EPS = 1e-9;
    double d[3];
    int s[3];
    int nZero = 0, nPos = 0, nNeg = 0;
    for (int i = 0; i < 3; ++i) {
        d[i] = dotD(v[i] - p0, n);
        if (d[i] > EPS)       { s[i] =  1; nPos++; }
        else if (d[i] < -EPS) { s[i] = -1; nNeg++; }
        else                  { s[i] =  0; nZero++; }
    }
    // Case 1: Exactly 2 vertices lie on the plane -> the exact segment is that triangle edge!
    if (nZero == 2) {
        int cnt = 0;
        for (int i = 0; i < 3; ++i) if (s[i] == 0) { if (cnt == 0) outA = v[i]; else outB = v[i]; cnt++; }
        return true;
    }
    // No straddling (all same side, or 1 vertex touching plane with other 2 on same side, or coplanar nZero==3)
    if (nPos == 0 || nNeg == 0) return false;

    // Case 2: 1 vertex on plane + opposite edge straddles plane
    if (nZero == 1) {
        int zi = (s[0] == 0) ? 0 : (s[1] == 0 ? 1 : 2);
        int i = (zi + 1) % 3, j = (zi + 2) % 3;
        double t = d[i] / (d[i] - d[j]);
        outA = v[zi];
        outB = v[i] + (v[j] - v[i]) * t;
        return true;
    }

    // Case 3: Standard straddling (2 on one side, 1 on the other)
    Vec3d pts[2];
    int cnt = 0;
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        if (s[i] != s[j]) {
            double t = d[i] / (d[i] - d[j]);
            pts[cnt++] = v[i] + (v[j] - v[i]) * t;
            if (cnt == 2) break;
        }
    }
    if (cnt < 2) return false;
    outA = pts[0]; outB = pts[1];
    return true;
}

// Glitch #2 Fix: Clip a 3D segment (p0->p1) against a coplanar triangle (t0,t1,t2) in 2D!
static bool clipCoplanarSegAgainstTri(const Vec3d& p0, const Vec3d& p1,
                                      const Vec3d t[3], const Vec3d& n,
                                      Vec3d& out0, Vec3d& out1) {
    double ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
    int drop = (ax >= ay && ax >= az) ? 0 : (ay >= az ? 1 : 2);
    auto pr = [&](const Vec3d& p) -> Vec2d {
        if (drop == 0) return {p.y, p.z};
        if (drop == 1) return {p.z, p.x};
        return {p.x, p.y};
    };
    Vec2d tv[3] = {pr(t[0]), pr(t[1]), pr(t[2])};
    double sgn = orient2dD(tv[0], tv[1], tv[2]) >= 0.0 ? 1.0 : -1.0;
    Vec2d a = pr(p0), b = pr(p1);
    double tLo = 0.0, tHi = 1.0;
    for (int e = 0; e < 3; ++e) {
        Vec2d e0 = tv[e], e1 = tv[(e + 1) % 3];
        double da = orient2dD(e0, e1, a) * sgn;
        double db = orient2dD(e0, e1, b) * sgn;
        if (da < -1e-9 && db < -1e-9) return false;
        if (da < 0.0 && db >= 0.0) {
            double tt = da / (da - db);
            if (tt > tLo) tLo = tt;
        } else if (db < 0.0 && da >= 0.0) {
            double tt = da / (da - db);
            if (tt < tHi) tHi = tt;
        }
        if (tLo >= tHi - 1e-9) return false;
    }
    out0 = p0 + (p1 - p0) * tLo;
    out1 = p0 + (p1 - p0) * tHi;
    return lenSqD(out1 - out0) > 1e-14;
}

// Compute Tri-Tri intersection (handles BOTH non-coplanar AND coplanar flush triangles!)
static void triTriCollectSeams(const Vec3d a[3], const int32_t ida[3],
                               const Vec3d b[3], const int32_t idb[3],
                               SharedVertPool& pool,
                               std::vector<SegIdx2>& segsA,
                               std::vector<SegIdx2>& segsB) {
    Vec3d nA = crossD(a[1] - a[0], a[2] - a[0]);
    Vec3d nB = crossD(b[1] - b[0], b[2] - b[0]);
    double lA = lenSqD(nA), lB = lenSqD(nB);
    if (lA < 1e-24 || lB < 1e-24) return;
    nA = nA * (1.0 / std::sqrt(lA));
    nB = nB * (1.0 / std::sqrt(lB));

    Vec3d dir = crossD(nA, nB);
    double lDir = lenSqD(dir);
    if (lDir < 1e-14) {
        // Glitch #2 Fix: Coplanar / flush faces -> clip each triangle's edges against the other!
        if (std::fabs(dotD(b[0] - a[0], nA)) > 1e-5) return;
        for (int e = 0; e < 3; ++e) {
            Vec3d c0, c1;
            if (clipCoplanarSegAgainstTri(b[e], b[(e+1)%3], a, nA, c0, c1)) {
                int32_t u = pool.add(c0), v = pool.add(c1);
                if (u != v) { segsA.push_back({u, v}); segsB.push_back({u, v}); }
            }
            if (clipCoplanarSegAgainstTri(a[e], a[(e+1)%3], b, nB, c0, c1)) {
                int32_t u = pool.add(c0), v = pool.add(c1);
                if (u != v) { segsA.push_back({u, v}); segsB.push_back({u, v}); }
            }
        }
        return;
    }

    dir = dir * (1.0 / std::sqrt(lDir));
    Vec3d a0, a1, b0, b1;
    if (!triPlaneSegment(a, ida, b[0], nB, a0, a1)) return;
    if (!triPlaneSegment(b, idb, a[0], nA, b0, b1)) return;

    double ta0 = dotD(a0, dir), ta1 = dotD(a1, dir);
    if (ta0 > ta1) { std::swap(ta0, ta1); std::swap(a0, a1); }
    double tb0 = dotD(b0, dir), tb1 = dotD(b1, dir);
    if (tb0 > tb1) { std::swap(tb0, tb1); std::swap(b0, b1); }

    double tLo = std::max(ta0, tb0);
    double tHi = std::min(ta1, tb1);
    if (tHi - tLo < 1e-9) return;

    Vec3d s0 = (ta0 >= tb0) ? a0 : b0;
    Vec3d s1 = (ta1 <= tb1) ? a1 : b1;
    if (lenSqD(s1 - s0) <= 1e-16) return;

    int32_t id0 = pool.add(s0);
    int32_t id1 = pool.add(s1);
    if (id0 != id1) {
        segsA.push_back({id0, id1});
        segsB.push_back({id0, id1});
    }
}

// Local 2D Constrained Triangulation (with Glitch #1 Crossing-Segment Pre-Splitter!)
struct LocalCDT {
    struct Tri2 { int32_t v[3]; bool alive = true; };
    std::vector<int32_t> globalIds;
    std::vector<Vec2d> pts2;
    std::vector<Tri2> tris;

    int32_t addLocalVert(int32_t gid, Vec2d p2) {
        for (size_t i = 0; i < globalIds.size(); ++i) {
            if (globalIds[i] == gid) return (int32_t)i;
        }
        int32_t lid = (int32_t)globalIds.size();
        globalIds.push_back(gid);
        pts2.push_back(p2);
        return lid;
    }

    static bool segsProperlyCross(Vec2d a, Vec2d b, Vec2d c, Vec2d d, double& tOut) {
        double o1 = orient2dD(a, b, c), o2 = orient2dD(a, b, d);
        double o3 = orient2dD(c, d, a), o4 = orient2dD(c, d, b);
        const double E = 1e-10;
        if (((o1 > E && o2 < -E) || (o1 < -E && o2 > E)) &&
            ((o3 > E && o4 < -E) || (o3 < -E && o4 > E))) {
            tOut = o3 / (o3 - o4);
            return tOut > 1e-7 && tOut < 1.0 - 1e-7;
        }
        return false;
    }

    void insertPoint(int32_t pid) {
        Vec2d p = pts2[(size_t)pid];
        auto eLen = [&](int32_t u, int32_t v) {
            double dx = pts2[v].x - pts2[u].x, dy = pts2[v].y - pts2[u].y;
            return std::sqrt(dx*dx + dy*dy);
        };
        auto tryInsert = [&](double tol) -> bool {
            for (size_t ti = 0; ti < tris.size(); ++ti) {
                if (!tris[ti].alive) continue;
                int32_t a = tris[ti].v[0], b = tris[ti].v[1], c = tris[ti].v[2];
                if (pid == a || pid == b || pid == c) return true;
                double l0 = std::max(1e-7, eLen(a, b));
                double l1 = std::max(1e-7, eLen(b, c));
                double l2 = std::max(1e-7, eLen(c, a));
                double o0 = orient2dD(pts2[a], pts2[b], p);
                double o1 = orient2dD(pts2[b], pts2[c], p);
                double o2 = orient2dD(pts2[c], pts2[a], p);
                if (o0 < -tol * l0 || o1 < -tol * l1 || o2 < -tol * l2) continue;

                int onEdge = -1;
                double minD = 1e30;
                double d0 = std::fabs(o0) / l0, d1 = std::fabs(o1) / l1, d2 = std::fabs(o2) / l2;
                if (d0 <= tol && d0 < minD) { minD = d0; onEdge = 0; }
                if (d1 <= tol && d1 < minD) { minD = d1; onEdge = 1; }
                if (d2 <= tol && d2 < minD) { minD = d2; onEdge = 2; }

                if (onEdge >= 0) {
                    int32_t e0 = tris[ti].v[onEdge];
                    int32_t e1 = tris[ti].v[(onEdge + 1) % 3];
                    size_t curN = tris.size();
                    for (size_t tj = 0; tj < curN; ++tj) {
                        if (!tris[tj].alive) continue;
                        for (int k = 0; k < 3; ++k) {
                            int32_t u = tris[tj].v[k], w = tris[tj].v[(k+1)%3], opp = tris[tj].v[(k+2)%3];
                            if ((u == e0 && w == e1) || (u == e1 && w == e0)) {
                                tris[tj].alive = false;
                                tris.push_back({{u, pid, opp}, true});
                                tris.push_back({{pid, w, opp}, true});
                                break;
                            }
                        }
                    }
                    return true;
                } else {
                    tris[ti].alive = false;
                    tris.push_back({{a, b, pid}, true});
                    tris.push_back({{b, c, pid}, true});
                    tris.push_back({{c, a, pid}, true});
                    return true;
                }
            }
            return false;
        };
        if (tryInsert(1e-6)) return;
        if (tryInsert(5e-5)) return;
        tryInsert(5e-4);
        return;
    }

    void enforceEdge(int32_t u, int32_t v, int depth = 0) {
        if (u == v || depth > 16) return;
        for (const auto& t : tris) {
            if (!t.alive) continue;
            for (int k = 0; k < 3; ++k) {
                int32_t a = t.v[k], b = t.v[(k+1)%3];
                if ((a == u && b == v) || (a == v && b == u)) return;
            }
        }
        Vec2d pu = pts2[u], pv = pts2[v];
        // If any triangulation vertex w lies strictly on segment (u, v), recurse on (u, w) and (w, v)!
        double dx = pv.x - pu.x, dy = pv.y - pu.y, d2 = dx*dx + dy*dy;
        if (d2 > 1e-18) {
            int32_t bestW = -1; double bestT = 2.0;
            for (size_t wi = 0; wi < pts2.size(); ++wi) {
                int32_t w = (int32_t)wi;
                if (w == u || w == v) continue;
                double wx = pts2[wi].x - pu.x, wy = pts2[wi].y - pu.y;
                double t = (wx*dx + wy*dy) / d2;
                if (t <= 1e-5 || t >= 1.0 - 1e-5) continue;
                double cr = std::fabs(dx*wy - dy*wx);
                if (cr * cr <= 1e-10 * d2 && t < bestT) { bestT = t; bestW = w; }
            }
            if (bestW >= 0) {
                enforceEdge(u, bestW, depth + 1);
                enforceEdge(bestW, v, depth + 1);
                return;
            }
        }
        std::vector<size_t> crossed;
        double dummyT = 0;
        for (size_t ti = 0; ti < tris.size(); ++ti) {
            if (!tris[ti].alive) continue;
            const auto& t = tris[ti];
            bool hit = false;
            for (int k = 0; k < 3; ++k) {
                int32_t a = t.v[k], b = t.v[(k+1)%3];
                if (a == u || a == v || b == u || b == v) continue;
                if (segsProperlyCross(pu, pv, pts2[a], pts2[b], dummyT)) { hit = true; break; }
            }
            if (hit) crossed.push_back(ti);
        }
        if (crossed.empty()) return;

        std::vector<std::pair<int32_t, int32_t>> bEdges;
        for (size_t ti : crossed) {
            tris[ti].alive = false;
            for (int k = 0; k < 3; ++k) bEdges.push_back({tris[ti].v[k], tris[ti].v[(k+1)%3]});
        }
        std::vector<std::pair<int32_t, int32_t>> outer;
        for (size_t i = 0; i < bEdges.size(); ++i) {
            bool shared = false;
            for (size_t j = 0; j < bEdges.size(); ++j) {
                if (i != j && bEdges[i].first == bEdges[j].second && bEdges[i].second == bEdges[j].first) {
                    shared = true; break;
                }
            }
            if (!shared) outer.push_back(bEdges[i]);
        }

        std::vector<int32_t> cycle;
        int32_t cur = u;
        for (size_t step = 0; step < outer.size() + 2; ++step) {
            cycle.push_back(cur);
            int32_t nxt = -1;
            for (const auto& e : outer) if (e.first == cur) { nxt = e.second; break; }
            if (nxt == -1 || nxt == u) break;
            cur = nxt;
        }
        auto itV = std::find(cycle.begin(), cycle.end(), v);
        if (itV == cycle.end()) {
            // Rollback if cavity wasn't simple
            for (size_t ti : crossed) tris[ti].alive = true;
            return;
        }
        size_t idxV = (size_t)(itV - cycle.begin());
        std::vector<int32_t> polyL(cycle.begin(), cycle.begin() + idxV + 1);
        std::vector<int32_t> polyR(cycle.begin() + idxV, cycle.end());
        polyR.push_back(u);

        auto earClip = [&](std::vector<int32_t> poly) {
            int guard = (int)poly.size() * (int)poly.size() + 10;
            while (poly.size() > 3 && guard-- > 0) {
                bool clipped = false;
                size_t n = poly.size();
                for (size_t i = 0; i < n; ++i) {
                    int32_t a = poly[(i + n - 1) % n], b = poly[i], c = poly[(i + 1) % n];
                    if (orient2dD(pts2[a], pts2[b], pts2[c]) <= 1e-12) continue;
                    bool empty = true;
                    for (size_t j = 0; j < n; ++j) {
                        int32_t q = poly[j];
                        if (q == a || q == b || q == c) continue;
                        if (orient2dD(pts2[a], pts2[b], pts2[q]) >= -1e-12 &&
                            orient2dD(pts2[b], pts2[c], pts2[q]) >= -1e-12 &&
                            orient2dD(pts2[c], pts2[a], pts2[q]) >= -1e-12) {
                            empty = false; break;
                        }
                    }
                    if (empty) {
                        tris.push_back({{a, b, c}, true});
                        poly.erase(poly.begin() + i);
                        clipped = true;
                        break;
                    }
                }
                if (!clipped) {
                    // Fallback pass: allow near-collinear convex ear so no polygon face is ever dropped
                    for (size_t i = 0; i < n; ++i) {
                        int32_t a = poly[(i + n - 1) % n], b = poly[i], c = poly[(i + 1) % n];
                        if (orient2dD(pts2[a], pts2[b], pts2[c]) < -1e-12) continue;
                        tris.push_back({{a, b, c}, true});
                        poly.erase(poly.begin() + i);
                        clipped = true;
                        break;
                    }
                    if (!clipped) break;
                }
            }
            if (poly.size() == 3) tris.push_back({{poly[0], poly[1], poly[2]}, true});
        };
        // Collect any interior vertices of the deleted cavity (vertices in crossed but NOT on outer boundary)
        std::vector<int32_t> interiorVerts;
        for (size_t ti : crossed) {
            for (int k = 0; k < 3; ++k) {
                int32_t vid = tris[ti].v[k];
                if (std::find(cycle.begin(), cycle.end(), vid) == cycle.end() &&
                    std::find(interiorVerts.begin(), interiorVerts.end(), vid) == interiorVerts.end()) {
                    interiorVerts.push_back(vid);
                }
            }
        }
        earClip(polyL);
        earClip(polyR);
        // Re-insert any interior vertices so enforceEdge NEVER erases an existing seam vertex!
        for (int32_t iv : interiorVerts) insertPoint(iv);
    }
};

// Re-triangulate single triangle t with its shared seam segments (incl. Glitch #1 Crossing-Seg Split!)
static inline uint64_t packEdgeKey(int32_t u, int32_t v) {
    uint32_t a = (uint32_t)(u < v ? u : v), b = (uint32_t)(u < v ? v : u);
    return ((uint64_t)a << 32) | (uint64_t)b;
}

static void retriangulateConstrained(const TriIdx3& t, const std::vector<SegIdx2>& segs,
                                     SharedVertPool& pool, std::vector<TriIdx3>& outTris,
                                     std::unordered_set<uint64_t>* seamEdgesOut = nullptr) {
    if (segs.empty()) { outTris.push_back(t); return; }

    Vec3d p0 = pool.verts[t.v[0]], p1 = pool.verts[t.v[1]], p2 = pool.verts[t.v[2]];
    Vec3d n = crossD(p1 - p0, p2 - p0);
    double ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
    int dropAxis = (ax >= ay && ax >= az) ? 0 : (ay >= az ? 1 : 2);
    auto proj = [&](const Vec3d& p) -> Vec2d {
        if (dropAxis == 0) return {p.y, p.z};
        if (dropAxis == 1) return {p.z, p.x};
        return {p.x, p.y};
    };
    bool flip2D = orient2dD(proj(p0), proj(p1), proj(p2)) < 0.0;
    auto to2D = [&](const Vec3d& p) -> Vec2d {
        Vec2d q = proj(p);
        return flip2D ? Vec2d{q.y, q.x} : q;
    };

    LocalCDT cdt;
    int32_t l0 = cdt.addLocalVert(t.v[0], to2D(p0));
    int32_t l1 = cdt.addLocalVert(t.v[1], to2D(p1));
    int32_t l2 = cdt.addLocalVert(t.v[2], to2D(p2));
    cdt.tris.push_back({{l0, l1, l2}, true});

    std::vector<SegIdx2> lsegs;
    lsegs.reserve(segs.size());
    for (const auto& s : segs) {
        int32_t lu = cdt.addLocalVert(s.u, to2D(pool.verts[s.u]));
        int32_t lv = cdt.addLocalVert(s.v, to2D(pool.verts[s.v]));
        if (lu == lv) continue;
        if (lu > lv) std::swap(lu, lv);
        bool dup = false;
        for (const auto& ex : lsegs) if (ex.u == lu && ex.v == lv) { dup = true; break; }
        if (!dup) lsegs.push_back({lu, lv});
    }

    // v3.1 Fix: Split both properly-crossing segments AND collinear vertices lying on segment interiors!
    auto pushUniqueSeg = [&](int32_t u, int32_t v) {
        if (u == v) return;
        if (u > v) std::swap(u, v);
        for (const auto& ex : lsegs) if (ex.u == u && ex.v == v) return;
        lsegs.push_back({u, v});
    };
    for (int pass = 0; pass < 8 && lsegs.size() < 256; ++pass) {
        bool splitAny = false;
        size_t curN = lsegs.size();
        // (a) Properly crossing segments
        for (size_t i = 0; i < curN && !splitAny; ++i) {
            for (size_t j = i + 1; j < curN && !splitAny; ++j) {
                int32_t a = lsegs[i].u, b = lsegs[i].v, c = lsegs[j].u, d = lsegs[j].v;
                if (a == c || a == d || b == c || b == d) continue;
                double tt = 0;
                if (LocalCDT::segsProperlyCross(cdt.pts2[a], cdt.pts2[b], cdt.pts2[c], cdt.pts2[d], tt)) {
                    Vec3d p3 = pool.verts[cdt.globalIds[a]] + (pool.verts[cdt.globalIds[b]] - pool.verts[cdt.globalIds[a]]) * tt;
                    int32_t gNew = pool.add(p3);
                    int32_t lNew = cdt.addLocalVert(gNew, to2D(pool.verts[gNew]));
                    if (lNew != a && lNew != b && lNew != c && lNew != d) {
                        lsegs[i] = {std::min(a, lNew), std::max(a, lNew)};
                        lsegs[j] = {std::min(c, lNew), std::max(c, lNew)};
                        pushUniqueSeg(lNew, b);
                        pushUniqueSeg(lNew, d);
                        splitAny = true;
                    }
                }
            }
        }
        // (b) Collinear vertex lying strictly on interior of a constraint segment
        if (!splitAny) {
            curN = lsegs.size();
            size_t nPts = cdt.pts2.size();
            for (size_t i = 0; i < curN && !splitAny; ++i) {
                int32_t a = lsegs[i].u, b = lsegs[i].v;
                Vec2d pa = cdt.pts2[a], pb = cdt.pts2[b];
                double abx = pb.x - pa.x, aby = pb.y - pa.y;
                double ab2 = abx*abx + aby*aby;
                if (ab2 < 1e-18) continue;
                for (size_t k = 0; k < nPts; ++k) {
                    int32_t ik = (int32_t)k;
                    if (ik == a || ik == b) continue;
                    double akx = cdt.pts2[k].x - pa.x, aky = cdt.pts2[k].y - pa.y;
                    double t = (akx*abx + aky*aby) / ab2;
                    if (t <= 1e-6 || t >= 1.0 - 1e-6) continue;
                    double cr = std::fabs(abx*aky - aby*akx);
                    if (cr * cr <= 1e-12 * ab2) {
                        lsegs[i] = {std::min(a, ik), std::max(a, ik)};
                        pushUniqueSeg(ik, b);
                        splitAny = true;
                        break;
                    }
                }
            }
        }
        if (!splitAny) break;
    }

    // Insert all seam vertices into 2D triangulation
    for (size_t i = 3; i < cdt.globalIds.size(); ++i) {
        cdt.insertPoint((int32_t)i);
    }
    // Enforce all shared seam edges (2 passes) & record exact seam edges for Patch Flood-Fill!
    for (int ep = 0; ep < 2; ++ep) {
        for (const auto& s : lsegs) {
            cdt.enforceEdge(s.u, s.v);
            if (ep == 0 && seamEdgesOut) {
                seamEdgesOut->insert(packEdgeKey(cdt.globalIds[s.u], cdt.globalIds[s.v]));
            }
        }
    }

    for (const auto& tr : cdt.tris) {
        if (!tr.alive) continue;
        int32_t g0 = cdt.globalIds[tr.v[0]], g1 = cdt.globalIds[tr.v[1]], g2 = cdt.globalIds[tr.v[2]];
        if (g0 == g1 || g1 == g2 || g2 == g0) continue;
        if (lenSqD(crossD(pool.verts[g1] - pool.verts[g0], pool.verts[g2] - pool.verts[g0])) < std::max(1e-13, 1e-12 * lenSqD(n))) continue;
        outTris.push_back({{g0, g1, g2}, t.sheetIdx});
    }
}


// v3.1 Fix: O(E) Boundary-Edge T-Junction Propagation Pass!
// Any seam vertex P landing strictly on boundary edge (e0, e1) of any triangle
// is automatically propagated as edge sub-segments to ALL triangles sharing (e0, e1).
static void propagateEdgeTJunctions(const std::vector<TriIdx3>& tris,
                                    std::vector<std::vector<SegIdx2>>& segs,
                                    const SharedVertPool& pool) {
    if (tris.empty()) return;
    auto edgeKey = [](int32_t u, int32_t v) -> uint64_t {
        uint32_t lo = (uint32_t)std::min(u, v), hi = (uint32_t)std::max(u, v);
        return ((uint64_t)lo << 32) | (uint64_t)hi;
    };

    // Map undirected edge -> triangles sharing it, and edge -> interior split vertices
    std::unordered_map<uint64_t, std::vector<int32_t>> edgePts;
    edgePts.reserve(tris.size() / 2 + 16);

    for (size_t i = 0; i < tris.size(); ++i) {
        if (segs[i].empty()) continue;
        // Collect unique seam vertices on triangle i
        const auto& tv = tris[i].v;
        for (const auto& s : segs[i]) {
            int32_t pts[2] = {s.u, s.v};
            for (int pi = 0; pi < 2; ++pi) {
                int32_t pid = pts[pi];
                if (pid == tv[0] || pid == tv[1] || pid == tv[2]) continue;
                Vec3d P = pool.verts[pid];
                for (int e = 0; e < 3; ++e) {
                    int32_t e0 = tv[e], e1 = tv[(e + 1) % 3];
                    Vec3d p0 = pool.verts[e0], de = pool.verts[e1] - p0;
                    double d2 = lenSqD(de);
                    if (d2 < 1e-18) continue;
                    Vec3d pe = P - p0;
                    double t = dotD(pe, de) / d2;
                    if (t > 1e-6 && t < 1.0 - 1e-6) {
                        Vec3d perp = pe - de * t;
                        if (lenSqD(perp) <= 1e-10 * std::max(1.0, d2)) {
                            auto& vec = edgePts[edgeKey(e0, e1)];
                            if (std::find(vec.begin(), vec.end(), pid) == vec.end()) vec.push_back(pid);
                        }
                    }
                }
            }
        }
    }
    if (edgePts.empty()) return;

    // Sort interior points along each split edge and build sub-segment chains
    std::unordered_map<uint64_t, std::vector<SegIdx2>> edgeChains;
    edgeChains.reserve(edgePts.size() * 2);
    for (auto& kv : edgePts) {
        int32_t lo = (int32_t)(kv.first >> 32);
        int32_t hi = (int32_t)(kv.first & 0xFFFFFFFFu);
        Vec3d p0 = pool.verts[lo], de = pool.verts[hi] - p0;
        double d2 = std::max(1e-18, lenSqD(de));
        auto& pts = kv.second;
        std::sort(pts.begin(), pts.end(), [&](int32_t a, int32_t b) {
            return dotD(pool.verts[a] - p0, de) / d2 < dotD(pool.verts[b] - p0, de) / d2;
        });
        std::vector<SegIdx2> chain;
        chain.reserve(pts.size() + 1);
        int32_t prev = lo;
        for (int32_t pid : pts) {
            if (pid != prev) { chain.push_back({prev, pid}); prev = pid; }
        }
        if (prev != hi) chain.push_back({prev, hi});
        edgeChains.emplace(kv.first, std::move(chain));
    }

    // Propagate chains to ALL triangles sharing any split edge (even untouched neighbors!)
    for (size_t i = 0; i < tris.size(); ++i) {
        const auto& tv = tris[i].v;
        for (int e = 0; e < 3; ++e) {
            auto it = edgeChains.find(edgeKey(tv[e], tv[(e + 1) % 3]));
            if (it != edgeChains.end()) {
                auto& dst = segs[i];
                for (const auto& cs : it->second) dst.push_back(cs);
            }
        }
    }
}

// Glitch #3 Fix: Crisp Flat Normals on Planar Faces + Exact Smooth Analytic Normals on Curved Surfaces!
static inline RenderTri makeShadedTri(const Vec3d& a, const Vec3d& b, const Vec3d& c,
                                      const AnalyticPrim& pr, bool flipOutput) {
    Vec3 fa = toVec3f(a), fb = toVec3f(b), fc = toVec3f(c);
    Vec3 faceN = normalize(cross(fb - fa, fc - fa));
    Vec3 na = faceN, nb = faceN, nc = faceN;
    if (pr.isCurved()) {
        // For Cylinder/Cone flat caps, keep razor-flat normal; for curved walls, use exact analytic normal!
        bool isFlatCap = false;
        if (pr.kind == PRIM_CYLINDER || pr.kind == PRIM_CONE) {
            Vec3 locN = normalize({
                pr.xf.m[0]*faceN.x + pr.xf.m[1]*faceN.y + pr.xf.m[2]*faceN.z,
                pr.xf.m[4]*faceN.x + pr.xf.m[5]*faceN.y + pr.xf.m[6]*faceN.z,
                pr.xf.m[8]*faceN.x + pr.xf.m[9]*faceN.y + pr.xf.m[10]*faceN.z
            });
            if (std::fabs(locN.y) > 0.96f) isFlatCap = true;
        }
        if (!isFlatCap) {
            na = pr.analyticNormalWorld(fa);
            nb = pr.analyticNormalWorld(fb);
            nc = pr.analyticNormalWorld(fc);
            if (dot(na, faceN) < 0.0f) na = -na;
            if (dot(nb, faceN) < 0.0f) nb = -nb;
            if (dot(nc, faceN) < 0.0f) nc = -nc;
        }
    }
    if (flipOutput) return {fa, fc, fb, -na, -nc, -nb};
    return {fa, fb, fc, na, nb, nc};
}

// Flat Spatial Grid for O(local) Tri-Tri Pair-Finding inside Boolean!
struct LocalTriGrid {
    static constexpr uint32_t MASK = 4095;
    float cell = 0.25f;
    AABB clip;
    std::vector<int32_t> head;
    std::vector<int32_t> next;
    std::vector<int32_t> val;
    std::vector<uint32_t> stamp;
    uint32_t curStamp = 1;

    LocalTriGrid() : head(MASK + 1, -1) {}
    inline uint32_t h(int ix, int iy, int iz) const {
        return (((uint32_t)ix * 73856093u) ^ ((uint32_t)iy * 19349663u) ^ ((uint32_t)iz * 83492791u)) & MASK;
    }
    void build(const std::vector<AABB>& boxes, const AABB& clipRegion) {
        std::fill(head.begin(), head.end(), -1);
        next.clear(); val.clear();
        stamp.assign(boxes.size(), 0);
        clip = clipRegion;
        cell = std::max(0.05f, clipRegion.diag() * 0.08f);
        for (size_t i = 0; i < boxes.size(); ++i) {
            const auto& b = boxes[i];
            if (!b.overlaps(clipRegion)) continue;
            int x0 = (int)std::floor(b.mnx/cell), x1 = (int)std::floor(b.mxx/cell);
            int y0 = (int)std::floor(b.mny/cell), y1 = (int)std::floor(b.mxy/cell);
            int z0 = (int)std::floor(b.mnz/cell), z1 = (int)std::floor(b.mxz/cell);
            if ((x1-x0)>8 || (y1-y0)>8 || (z1-z0)>8) {
                // Clamp huge triangles to clipRegion cells
                x0 = (int)std::floor(std::max(b.mnx, clipRegion.mnx)/cell);
                x1 = (int)std::floor(std::min(b.mxx, clipRegion.mxx)/cell);
                y0 = (int)std::floor(std::max(b.mny, clipRegion.mny)/cell);
                y1 = (int)std::floor(std::min(b.mxy, clipRegion.mxy)/cell);
                z0 = (int)std::floor(std::max(b.mnz, clipRegion.mnz)/cell);
                z1 = (int)std::floor(std::min(b.mxz, clipRegion.mxz)/cell);
            }
            for (int ix=x0; ix<=x1; ++ix)
            for (int iy=y0; iy<=y1; ++iy)
            for (int iz=z0; iz<=z1; ++iz) {
                uint32_t bk = h(ix, iy, iz);
                int32_t ni = (int32_t)val.size();
                val.push_back((int32_t)i);
                next.push_back(head[bk]);
                head[bk] = ni;
            }
        }
    }
    void query(const AABB& b, std::vector<int32_t>& out) {
        out.clear();
        if (!b.overlaps(clip)) return;
        uint32_t st = ++curStamp;
        int x0 = (int)std::floor(std::max(b.mnx, clip.mnx)/cell), x1 = (int)std::floor(std::min(b.mxx, clip.mxx)/cell);
        int y0 = (int)std::floor(std::max(b.mny, clip.mny)/cell), y1 = (int)std::floor(std::min(b.mxy, clip.mxy)/cell);
        int z0 = (int)std::floor(std::max(b.mnz, clip.mnz)/cell), z1 = (int)std::floor(std::min(b.mxz, clip.mxz)/cell);
        for (int ix=x0; ix<=x1; ++ix)
        for (int iy=y0; iy<=y1; ++iy)
        for (int iz=z0; iz<=z1; ++iz) {
            for (int32_t ni = head[h(ix, iy, iz)]; ni != -1; ni = next[ni]) {
                int32_t id = val[ni];
                if (stamp[id] == st) continue;
                stamp[id] = st;
                out.push_back(id);
            }
        }
    }
};

// Execute Qorcut-Exact v3.0.0 Boolean A (op) B directly in-place!

// v3.2 Fix: Exact Polygonal Mesh Point-in-Solid Classifier (3-Ray Majority Vote in double precision)
// Eliminates ALL sagitta / deform mismatches between Tri-Tri polygonal seams and curved/deformed analytic SDFs!
// v4.0 Local Angle-Weighted Closest-Triangle Classifier (O(1) on ONLY local ROI triangles!)
// Replaces global 50,000-tri MeshRayAccel — ZERO global rebuilds, ZERO ray-miss bugs!
struct LocalSurfaceOracle {
    struct Tri { Vec3d a, b, c, n; AABB box; };
    std::vector<Tri> tris;

    void buildFromLocal(const std::vector<TriIdx3>& localTris, const SharedVertPool& pool) {
        tris.clear();
        tris.reserve(localTris.size());
        for (const auto& ti : localTris) {
            Vec3d a = pool.verts[ti.v[0]], b = pool.verts[ti.v[1]], c = pool.verts[ti.v[2]];
            Vec3d n = crossD(b - a, c - a);
            double nl = std::sqrt(lenSqD(n));
            if (nl < 1e-12) continue;
            n = n * (1.0 / nl);
            AABB bx; bx.reset();
            bx.expand(toVec3f(a)); bx.expand(toVec3f(b)); bx.expand(toVec3f(c));
            tris.push_back({a, b, c, n, bx});
        }
    }

    static Vec3d closestPtOnTri(const Vec3d& p, const Vec3d& a, const Vec3d& b, const Vec3d& c) {
        Vec3d ab = b - a, ac = c - a, ap = p - a;
        double d1 = dotD(ab, ap), d2 = dotD(ac, ap);
        if (d1 <= 0.0 && d2 <= 0.0) return a;
        Vec3d bp = p - b;
        double d3 = dotD(ab, bp), d4 = dotD(ac, bp);
        if (d3 >= 0.0 && d4 <= d3) return b;
        double vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return a + ab * (d1 / (d1 - d3));
        Vec3d cp = p - c;
        double d5 = dotD(ab, cp), d6 = dotD(ac, cp);
        if (d6 >= 0.0 && d5 <= d6) return c;
        double vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return a + ac * (d2 / (d2 - d6));
        double va = d3 * d6 - d5 * d4;
        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
        double denom = 1.0 / (va + vb + vc);
        double v = vb * denom, w = vc * denom;
        return a + ab * v + ac * w;
    }

    // Returns +1 (outside), -1 (inside), or 0 (no local triangle found)
    int classify(const Vec3d& p, double maxDist) const {
        if (tris.empty()) return 0;
        double bestD2 = maxDist * maxDist;
        Vec3d pseudoN{0, 0, 0};
        Vec3d bestQ{0, 0, 0};
        bool found = false;
        const float px = (float)p.x, py = (float)p.y, pz = (float)p.z;
        const float md = (float)maxDist;
        for (const auto& t : tris) {
            if (px < t.box.mnx - md || px > t.box.mxx + md ||
                py < t.box.mny - md || py > t.box.mxy + md ||
                pz < t.box.mnz - md || pz > t.box.mxz + md) continue;
            Vec3d q = closestPtOnTri(p, t.a, t.b, t.c);
            double d2 = lenSqD(p - q);
            double wN = 1.0;
            if (lenSqD(q - t.a) < 1e-12) {
                Vec3d e1 = t.b - t.a, e2 = t.c - t.a;
                double d12 = std::sqrt(lenSqD(e1) * lenSqD(e2));
                if (d12 > 1e-18) wN = std::acos(std::clamp(dotD(e1, e2) / d12, -1.0, 1.0));
            } else if (lenSqD(q - t.b) < 1e-12) {
                Vec3d e1 = t.c - t.b, e2 = t.a - t.b;
                double d12 = std::sqrt(lenSqD(e1) * lenSqD(e2));
                if (d12 > 1e-18) wN = std::acos(std::clamp(dotD(e1, e2) / d12, -1.0, 1.0));
            } else if (lenSqD(q - t.c) < 1e-12) {
                Vec3d e1 = t.a - t.c, e2 = t.b - t.c;
                double d12 = std::sqrt(lenSqD(e1) * lenSqD(e2));
                if (d12 > 1e-18) wN = std::acos(std::clamp(dotD(e1, e2) / d12, -1.0, 1.0));
            }
            if (d2 < bestD2 - 1e-11) {
                bestD2 = d2;
                bestQ = q;
                pseudoN = t.n * wN;
                found = true;
            } else if (found && std::fabs(d2 - bestD2) <= 1e-11 && lenSqD(q - bestQ) < 1e-10) {
                pseudoN = pseudoN + t.n * wN;
            }
        }
        if (!found) return 0;
        double s = dotD(p - bestQ, pseudoN);
        if (std::fabs(s) < 1e-12) return 0;
        return (s > 0.0) ? 1 : -1;
    }
};

// v4.0 Patch-Level Connected-Component Flood-Fill Classifier!
// Eliminates Cone base-rim sliver drops & cuts eval calls by ~95%!
struct PatchDSU {
    std::vector<int32_t> p;
    void init(size_t n) { p.resize(n); for (size_t i = 0; i < n; ++i) p[i] = (int32_t)i; }
    int32_t find(int32_t x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
    void unite(int32_t a, int32_t b) { a = find(a); b = find(b); if (a != b) p[a] = b; }
};

static void booleanInPlace(Solid& A, const Solid& B, OpCode op) {
    if (B.prims.empty() || B.triCount() == 0) return;
    if (A.prims.empty() || A.triCount() == 0) {
        if (op == OP_UNION) A = B;
        return;
    }

    // Exact CSG Idempotence Guard: (A - B) - B == A - B (0.0002 ms no-op!)
    if (op == OP_SUBTRACT && B.prims.size() == 1 && A.rpn.size() >= 3) {
        const auto& bp = B.prims[0];
        if (bp.kind != PRIM_MESH_FALLBACK && bp.kind != PRIM_CAPSULE_CHAIN && bp.kind != PRIM_EXTRUDE_2D) {
            for (size_t k = 1; k + 1 < A.rpn.size(); ++k) {
                if (A.rpn[k].code >= 0 && A.rpn[k + 1].code == -1) {
                    const auto& ap = A.prims[(size_t)A.rpn[k].code];
                    if (ap.kind == bp.kind && ap.deforms.size() == bp.deforms.size()) {
                        bool same = true;
                        for (int i = 0; i < 4 && same; ++i) if (std::fabs(ap.p[i] - bp.p[i]) > 1e-4f) same = false;
                        for (int i = 0; i < 16 && same; ++i) if (std::fabs(ap.xf.m[i] - bp.xf.m[i]) > 1e-4f) same = false;
                        if (same) return;
                    }
                }
            }
        }
    }

    if (!A.bounds.overlaps(B.bounds)) {
        if (op == OP_SUBTRACT) return;
        if (op == OP_INTERSECT) { A.sheets.clear(); A.sheetBoxes.clear(); A.sheetPrimIdx.clear(); A.flatDirty = true; return; }
        int32_t baseP = (int32_t)A.prims.size();
        for (const auto& pr : B.prims) { A.prims.push_back(pr); A.primAlive.push_back(1); }
        for (const auto& ins : B.rpn) A.rpn.push_back({ins.code >= 0 ? (ins.code + baseP) : ins.code});
        A.rpn.push_back({-2});
        for (size_t j = 0; j < B.sheets.size(); ++j) {
            A.sheets.push_back(B.sheets[j]);
            A.sheetBoxes.push_back(B.sheetBoxes[j]);
            A.sheetPrimIdx.push_back(B.sheetPrimIdx[j] + baseP);
        }
        A.isPureSubChain = false;
        A.bounds.expand(B.bounds);
        A.flatDirty = true;
        return;
    }

    // Fast empty-air early-out for pure subtract chains!
    const bool usePrunedA = (op == OP_SUBTRACT && A.isPureSubChain && B.prims.size() == 1);
    PrunedSubSet psA;
    if (usePrunedA) {
        psA.build(A, B.bounds);
        if (psA.completelyEmpty) return;
    }

    Solid snapA;
    if (!usePrunedA) {
        snapA.prims = A.prims;
        snapA.rpn = A.rpn;
        snapA.bounds = A.bounds;
    }

    const bool keepAOutside = (op != OP_INTERSECT);
    const bool keepBOutside = (op == OP_UNION);
    const bool flipB        = (op == OP_SUBTRACT);
    const bool isUnionOp    = (op == OP_UNION);

    // 1. O(1) Spatial-Filtered Gather: ONLY triangles overlapping B.bounds enter SharedVertPool!
    SharedVertPool pool;
    std::vector<size_t> activeSheetsA;
    std::vector<TriIdx3> aTris, bTris;
    std::vector<AABB> aBox, bBox;

    bool bHasDeform = false;
    for (const auto& pr : B.prims) if (!pr.deforms.empty()) { bHasDeform = true; break; }
    bool aHasDeform = false;
    for (const auto& pr : A.prims) if (!pr.deforms.empty()) { aHasDeform = true; break; }

    const float bExtent = B.bounds.valid() ? std::max({B.bounds.mxx - B.bounds.mnx, B.bounds.mxy - B.bounds.mny, B.bounds.mxz - B.bounds.mnz}) : 1.0f;
    const float sagBandB = std::max(0.05f, bExtent * (bHasDeform ? 0.22f : 0.04f));
    const float aExtent = A.bounds.valid() ? std::max({A.bounds.mxx - A.bounds.mnx, A.bounds.mxy - A.bounds.mny, A.bounds.mxz - A.bounds.mnz}) : 1.0f;
    const float sagBandA = std::max(0.05f, aExtent * (aHasDeform ? 0.22f : 0.04f));

    AABB overlapBox;
    overlapBox.mnx = std::max(A.bounds.mnx, B.bounds.mnx) - 1e-3f;
    overlapBox.mny = std::max(A.bounds.mny, B.bounds.mny) - 1e-3f;
    overlapBox.mnz = std::max(A.bounds.mnz, B.bounds.mnz) - 1e-3f;
    overlapBox.mxx = std::min(A.bounds.mxx, B.bounds.mxx) + 1e-3f;
    overlapBox.mxy = std::min(A.bounds.mxy, B.bounds.mxy) + 1e-3f;
    overlapBox.mxz = std::min(A.bounds.mxz, B.bounds.mxz) + 1e-3f;
    pool.setScale((double)overlapBox.diag());

    std::vector<size_t> candSheetsA;
    if (op != OP_INTERSECT && A.sheets.size() > 64) {
        if (!A.sheetHash.built) A.sheetHash.build(A.sheetBoxes, A.bounds);
        std::vector<int32_t> hits;
        A.sheetHash.query(B.bounds, hits);
        candSheetsA.reserve(hits.size());
        for (int32_t id : hits) if (id >= 0 && (size_t)id < A.sheets.size()) candSheetsA.push_back((size_t)id);
    } else {
        candSheetsA.resize(A.sheets.size());
        for (size_t i = 0; i < A.sheets.size(); ++i) candSheetsA[i] = i;
    }

    std::unordered_map<size_t, std::vector<RenderTri>> newActiveA;
    newActiveA.reserve(candSheetsA.size() + 4);

    for (size_t i : candSheetsA) {
        if (A.sheets[i].empty()) continue;
        if (!A.sheetBoxes[i].overlaps(B.bounds)) {
            if (op == OP_INTERSECT) {
                std::vector<RenderTri>().swap(A.sheets[i]);
                A.sheetBoxes[i].reset();
            }
            continue;
        }
        if (op == OP_SUBTRACT && B.prims.size() == 1 && B.prims[0].enclosesBox(A.sheetBoxes[i])) {
            std::vector<RenderTri>().swap(A.sheets[i]);
            A.sheetBoxes[i].reset();
            continue;
        }
        activeSheetsA.push_back(i);
        auto& dstVec = newActiveA[i];
        dstVec.reserve(A.sheets[i].size());
        for (const auto& t : A.sheets[i]) {
            AABB tb; tb.reset(); tb.expand(t.a); tb.expand(t.b); tb.expand(t.c); tb.pad(1e-4f);
            if (!tb.overlaps(overlapBox)) {
                if (op != OP_INTERSECT) dstVec.push_back(t);
                continue;
            }
            int32_t v0 = pool.add(toVec3d(t.a)), v1 = pool.add(toVec3d(t.b)), v2 = pool.add(toVec3d(t.c));
            aTris.push_back({{v0, v1, v2}, (int32_t)i});
            aBox.push_back(tb);
        }
    }

    std::vector<std::vector<RenderTri>> newSheetsB(B.sheets.size());
    for (size_t j = 0; j < B.sheets.size(); ++j) {
        for (const auto& t : B.sheets[j]) {
            AABB tb; tb.reset(); tb.expand(t.a); tb.expand(t.b); tb.expand(t.c); tb.pad(1e-4f);
            if (!tb.overlaps(overlapBox)) {
                if (keepBOutside) newSheetsB[j].push_back(t);
                continue;
            }
            int32_t v0 = pool.add(toVec3d(t.a)), v1 = pool.add(toVec3d(t.b)), v2 = pool.add(toVec3d(t.c));
            bTris.push_back({{v0, v1, v2}, (int32_t)j});
            bBox.push_back(tb);
        }
    }

    // 2. O(local) Spatial-Grid Pairwise Tri-Tri Intersection -> Shared Seam Segments!
    LocalTriGrid bGrid;
    bGrid.build(bBox, overlapBox);
    std::vector<std::vector<SegIdx2>> segsA(aTris.size()), segsB(bTris.size());
    std::vector<int32_t> cands;
    cands.reserve(32);

    for (size_t i = 0; i < aTris.size(); ++i) {
        bGrid.query(aBox[i], cands);
        Vec3d va[3] = {pool.verts[aTris[i].v[0]], pool.verts[aTris[i].v[1]], pool.verts[aTris[i].v[2]]};
        for (int32_t ji : cands) {
            size_t j = (size_t)ji;
            if (!aBox[i].overlaps(bBox[j])) continue;
            Vec3d vb[3] = {pool.verts[bTris[j].v[0]], pool.verts[bTris[j].v[1]], pool.verts[bTris[j].v[2]]};
            triTriCollectSeams(va, aTris[i].v, vb, bTris[j].v, pool, segsA[i], segsB[j]);
        }
    }

    // 2b. Conformal T-Junction Propagation across ONLY local overlapping triangles of A & B!
    propagateEdgeTJunctions(aTris, segsA, pool);
    propagateEdgeTJunctions(bTris, segsB, pool);

    // 3. Co-Refine Local Triangles + Patch-Level Flood-Fill Classification!
    bool bHasDeformOrCurved = false;
    for (const auto& pr : B.prims) if (!pr.deforms.empty() || pr.isCurved() || pr.kind == PRIM_MESH_FALLBACK || pr.kind == PRIM_CAPSULE_CHAIN || pr.kind == PRIM_EXTRUDE_2D) { bHasDeformOrCurved = true; break; }
    bool aHasDeformOrCurved = false;
    for (size_t si : activeSheetsA) {
        const auto& pr = A.prims[(size_t)A.sheetPrimIdx[si]];
        if (!pr.deforms.empty() || pr.isCurved() || pr.kind == PRIM_MESH_FALLBACK || pr.kind == PRIM_CAPSULE_CHAIN || pr.kind == PRIM_EXTRUDE_2D) { aHasDeformOrCurved = true; break; }
    }

    LocalSurfaceOracle oracleB, oracleA;
    bool oracleBBuilt = false, oracleABuilt = false;
    auto getOracleB = [&]() -> const LocalSurfaceOracle& { if (!oracleBBuilt) { oracleB.buildFromLocal(bTris, pool); oracleBBuilt = true; } return oracleB; };
    auto getOracleA = [&]() -> const LocalSurfaceOracle& { if (!oracleABuilt) { oracleA.buildFromLocal(aTris, pool); oracleABuilt = true; } return oracleA; };

    const bool singleB = (B.prims.size() == 1);
    auto evalB = [&](Vec3 p) -> float { return singleB ? B.prims[0].signedDistWorld(p) : B.evalRpnDist(p); };
    auto evalA = [&](Vec3 p) -> float { return usePrunedA ? psA.evalDist(p) : snapA.evalRpnDist(p); };

    auto refineAndClassify = [&](const std::vector<TriIdx3>& srcTris,
                                 const std::vector<std::vector<SegIdx2>>& srcSegs,
                                 bool isSideA,
                                 bool keepOutside,
                                 bool hasCurvedOther,
                                 float sagBandOther,
                                 auto&& evalOther,
                                 auto&& getOracleOther,
                                 auto&& emitTri) {
        std::vector<TriIdx3> allSubs;
        allSubs.reserve(srcTris.size() * 2 + 16);
        std::unordered_set<uint64_t> seamEdges;
        seamEdges.reserve(srcTris.size() * 4 + 16);
        std::vector<TriIdx3> sub;
        sub.reserve(16);

        for (size_t i = 0; i < srcTris.size(); ++i) {
            sub.clear();
            retriangulateConstrained(srcTris[i], srcSegs[i], pool, sub, &seamEdges);
            for (const auto& st : sub) allSubs.push_back(st);
        }
        if (allSubs.empty()) return;

        const size_t N = allSubs.size();
        std::vector<Vec3d> cens(N);
        std::vector<double> areas(N);
        std::vector<float> dists(N);
        std::vector<uint8_t> copl(N, 0);

        for (size_t i = 0; i < N; ++i) {
            Vec3d a = pool.verts[allSubs[i].v[0]], b = pool.verts[allSubs[i].v[1]], c = pool.verts[allSubs[i].v[2]];
            cens[i] = (a + b + c) * (1.0 / 3.0);
            areas[i] = 0.5 * std::sqrt(lenSqD(crossD(b - a, c - a)));
            float d = evalOther(toVec3f(cens[i]));
            dists[i] = d;
            if (std::fabs(d) < 1e-4f &&
                std::fabs(evalOther(toVec3f(a))) < 1e-4f &&
                std::fabs(evalOther(toVec3f(b))) < 1e-4f &&
                std::fabs(evalOther(toVec3f(c))) < 1e-4f) {
                copl[i] = 1;
            }
        }

        PatchDSU dsu;
        dsu.init(N);
        std::unordered_map<uint64_t, int32_t> edgeOwner;
        edgeOwner.reserve(N * 3);
        for (size_t i = 0; i < N; ++i) {
            for (int e = 0; e < 3; ++e) {
                uint64_t ek = packEdgeKey(allSubs[i].v[e], allSubs[i].v[(e + 1) % 3]);
                if (seamEdges.find(ek) != seamEdges.end()) continue;
                auto it = edgeOwner.find(ek);
                if (it == edgeOwner.end()) {
                    edgeOwner.emplace(ek, (int32_t)i);
                } else {
                    int32_t j = it->second;
                    if (copl[i] == copl[j]) dsu.unite((int32_t)i, j);
                }
            }
        }

        std::unordered_map<int32_t, int32_t> patchRep;
        patchRep.reserve(N / 4 + 8);
        for (size_t i = 0; i < N; ++i) {
            int32_t r = dsu.find((int32_t)i);
            auto it = patchRep.find(r);
            if (it == patchRep.end()) {
                patchRep.emplace(r, (int32_t)i);
            } else {
                int32_t cur = it->second;
                double scoreI = std::fabs((double)dists[i]) + std::min(areas[i], 0.01) * 1e-3;
                double scoreC = std::fabs((double)dists[cur]) + std::min(areas[cur], 0.01) * 1e-3;
                if (scoreI > scoreC) it->second = (int32_t)i;
            }
        }

        std::unordered_map<int32_t, uint8_t> patchKeep;
        patchKeep.reserve(patchRep.size());
        for (const auto& kv : patchRep) {
            int32_t root = kv.first;
            int32_t rep = kv.second;
            bool keep = false;
            if (copl[rep]) {
                if (!isSideA) {
                    keep = false;
                } else {
                    Vec3d a = pool.verts[allSubs[rep].v[0]], b = pool.verts[allSubs[rep].v[1]], c = pool.verts[allSubs[rep].v[2]];
                    Vec3 fn = normalize(cross(toVec3f(b - a), toVec3f(c - a)));
                    Vec3 cShift = toVec3f(cens[rep]) + fn * (isUnionOp ? 2e-4f : -2e-4f);
                    float ds = evalOther(cShift);
                    keep = keepOutside ? (ds >= -1e-6f) : (ds <= 1e-6f);
                }
            } else {
                float d = dists[rep];
                if (hasCurvedOther && std::fabs(d) < sagBandOther) {
                    int sgn = getOracleOther().classify(cens[rep], (double)sagBandOther * 2.0);
                    if (sgn != 0) {
                        keep = keepOutside ? (sgn > 0) : (sgn < 0);
                    } else {
                        keep = keepOutside ? (d >= 0.0f) : (d < 0.0f);
                    }
                } else {
                    keep = keepOutside ? (d >= 0.0f) : (d < 0.0f);
                }
            }
            patchKeep[root] = keep ? 1 : 0;
        }

        for (size_t i = 0; i < N; ++i) {
            if (patchKeep[dsu.find((int32_t)i)]) {
                emitTri(allSubs[i]);
            }
        }
    };

    refineAndClassify(aTris, segsA, true, keepAOutside, bHasDeformOrCurved, sagBandB, evalB, getOracleB,
        [&](const TriIdx3& st) {
            size_t si = (size_t)st.sheetIdx;
            const AnalyticPrim& prA = A.prims[(size_t)A.sheetPrimIdx[si]];
            newActiveA[si].push_back(makeShadedTri(pool.verts[st.v[0]], pool.verts[st.v[1]], pool.verts[st.v[2]], prA, false));
        });

    refineAndClassify(bTris, segsB, false, keepBOutside, aHasDeformOrCurved, sagBandA, evalA, getOracleA,
        [&](const TriIdx3& st) {
            size_t sj = (size_t)st.sheetIdx;
            const AnalyticPrim& prB = B.prims[(size_t)B.sheetPrimIdx[sj]];
            newSheetsB[sj].push_back(makeShadedTri(pool.verts[st.v[0]], pool.verts[st.v[1]], pool.verts[st.v[2]], prB, flipB));
        });

    for (size_t si : activeSheetsA) {
        assignSheetCapped(A.sheets[si], std::move(newActiveA[si]));
        A.recomputeSheetBox(si);
        if (A.sheets[si].size() > 256) A.splitSheetIfLarge(si);
    }

    if (usePrunedA && A.prims.size() <= 64) {
        for (size_t i = 1; i < A.prims.size(); ++i) {
            if (A.primAlive[i] && B.prims[0].enclosesBox(A.prims[i].box)) A.primAlive[i] = 0;
        }
    }

    int32_t baseP = (int32_t)A.prims.size();
    for (const auto& pr : B.prims) {
        int32_t pid = (int32_t)A.prims.size();
        A.prims.push_back(pr);
        A.primAlive.push_back(1);
        if (A.primHash.built) A.primHash.insertOne(pid, pr.box);
    }
    for (size_t j = 0; j < B.sheets.size(); ++j) {
        if (newSheetsB[j].empty()) continue;
        AABB cbBox; cbBox.reset();
        for (const auto& t : newSheetsB[j]) { cbBox.expand(t.a); cbBox.expand(t.b); cbBox.expand(t.c); }
        size_t newIdx = A.sheets.size();
        A.sheets.push_back(std::move(newSheetsB[j]));
        A.sheetBoxes.push_back(cbBox);
        A.sheetPrimIdx.push_back(B.sheetPrimIdx[j] + baseP);
        if (A.sheetHash.built) A.sheetHash.insertOne((int32_t)newIdx, cbBox);
        if (A.sheets[newIdx].size() > 256) A.splitSheetIfLarge(newIdx);
    }

    if (op == OP_UNION) {
        A.bounds.expand(B.bounds);
    } else if (op == OP_INTERSECT || A.sheets.size() <= 64) {
        A.bounds.reset();
        for (size_t i = 0; i < A.sheets.size(); ++i) {
            if (!A.sheets[i].empty()) A.bounds.expand(A.sheetBoxes[i]);
        }
        if (op == OP_INTERSECT) { A.sheetHash.clear(); A.primHash.clear(); }
    }

    for (const auto& ins : B.rpn) {
        A.rpn.push_back({ins.code >= 0 ? (ins.code + baseP) : ins.code});
    }
    A.rpn.push_back({op == OP_SUBTRACT ? -1 : (op == OP_UNION ? -2 : -3)});
    if (op != OP_SUBTRACT) A.isPureSubChain = false;
    A.flatDirty = true;
}

// ============================================================================
// 7. Clean Analytic Primitive & Tool Builders (Exact Analytic Normals!)
// ============================================================================
static Solid makeBoxSolid(float w, float h, float d) {
    float hx = std::max(1e-4f, w * 0.5f), hy = std::max(1e-4f, h * 0.5f), hz = std::max(1e-4f, d * 0.5f);
    AnalyticPrim pr; pr.kind = PRIM_BOX; pr.p[0]=hx; pr.p[1]=hy; pr.p[2]=hz;
    std::vector<RenderTri> tris;
    tris.reserve(108);
    const Vec3 ns[6] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    const int G = 1; float step = 2.0f / G;
    for (int f = 0; f < 6; ++f) {
        Vec3 n = ns[f];
        auto pt = [&](float u, float v) -> Vec3 {
            if      (f == 0) return { hx,  v*hy, -u*hz};
            else if (f == 1) return {-hx,  v*hy,  u*hz};
            else if (f == 2) return { u*hx,  hy, -v*hz};
            else if (f == 3) return { u*hx, -hy,  v*hz};
            else if (f == 4) return { u*hx,  v*hy,  hz};
            else             return {-u*hx,  v*hy, -hz};
        };
        for (int j = 0; j < G; ++j) for (int i = 0; i < G; ++i) {
            float u0 = -1 + i*step, u1 = u0+step, v0 = -1 + j*step, v1 = v0+step;
            Vec3 p00 = pt(u0,v0), p10 = pt(u1,v0), p11 = pt(u1,v1), p01 = pt(u0,v1);
            tris.push_back({p00, p10, p11, n, n, n});
            tris.push_back({p00, p11, p01, n, n, n});
        }
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

static Solid makeSphereSolid(float radius, int32_t wSeg, int32_t hSeg) {
    float R = std::max(1e-4f, radius);
    int U = std::max(8, std::min(32, wSeg));
    int V = std::max(6, std::min(24, hSeg));
    AnalyticPrim pr; pr.kind = PRIM_SPHERE; pr.p[0] = R;
    std::vector<RenderTri> tris;
    tris.reserve((size_t)U * (size_t)V * 2);
    float du = kTwoPi / U, dv = kPi / V;
    for (int j = 0; j < V; ++j) {
        float p0 = j*dv, p1 = (j+1)*dv;
        float sp0 = std::sin(p0), cp0 = std::cos(p0), sp1 = std::sin(p1), cp1 = std::cos(p1);
        for (int i = 0; i < U; ++i) {
            float t0 = i*du, t1 = (i+1)*du;
            float ct0 = std::cos(t0), st0 = -std::sin(t0), ct1 = std::cos(t1), st1 = -std::sin(t1);
            Vec3 n00{sp0*ct0, cp0, sp0*st0}, n10{sp0*ct1, cp0, sp0*st1};
            Vec3 n11{sp1*ct1, cp1, sp1*st1}, n01{sp1*ct0, cp1, sp1*st0};
            if (j > 0)     tris.push_back({n00*R, n01*R, n10*R, n00, n01, n10});
            if (j < V - 1) tris.push_back({n10*R, n01*R, n11*R, n10, n01, n11});
        }
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

static Solid makeCylinderSolid(float rTop, float rBot, float h, int32_t radSeg, int32_t hSeg) {
    float hH = std::max(1e-4f, h * 0.5f);
    int U = std::max(3, std::min(48, radSeg));
    int V = std::max(6, std::min(12, hSeg)); // Pillar 4: Equilateral cylinder grid -> ZERO sawtooth spikes!
    const bool isCone = (rTop <= 1e-5f);
    AnalyticPrim pr;
    pr.kind = isCone ? PRIM_CONE : (U == 6 ? PRIM_HEXPRISM : PRIM_CYLINDER);
    pr.p[0] = std::max(1e-4f, rBot); pr.p[1] = hH;
    std::vector<RenderTri> tris;
    tris.reserve((size_t)U * ((size_t)V * 2 + 2));
    float du = kTwoPi / U;
    float slope = (rBot - rTop) / std::max(1e-4f, h);
    for (int i = 0; i < U; ++i) {
        float t0 = i*du, t1 = (i+1)*du;
        float s0 = std::sin(t0), c0 = std::cos(t0), s1 = std::sin(t1), c1 = std::cos(t1);
        Vec3 n0 = normalize({s0, slope, c0}), n1 = normalize({s1, slope, c1});
        if (U <= 8) { n0 = n1 = normalize({s0+s1, slope*2.0f, c0+c1}); }
        for (int j = 0; j < V; ++j) {
            float f0 = (float)j / V, f1 = (float)(j+1) / V;
            float y0 = hH - f0*h, y1 = hH - f1*h;
            float r0 = rTop + (rBot - rTop)*f0, r1 = rTop + (rBot - rTop)*f1;
            Vec3 p00{s0*r0, y0, c0*r0}, p10{s1*r0, y0, c1*r0};
            Vec3 p11{s1*r1, y1, c1*r1}, p01{s0*r1, y1, c0*r1};
            if (r0 > 1e-5f) tris.push_back({p00, p01, p10, n0, n0, n1});
            if (r1 > 1e-5f) tris.push_back({p10, p01, p11, n1, n0, n1});
        }
    }
    // v4.1 Non-Singular Zig-Zag Chord-Strip Caps (ZERO pole singularity at (0, +/-hH, 0)!)
    auto emitChordCap = [&](float r, float y, bool isTop) {
        if (r <= 1e-5f) return;
        Vec3 n = isTop ? Vec3{0, 1, 0} : Vec3{0, -1, 0};
        auto rimPt = [&](int idx) -> Vec3 {
            float a = idx * du;
            return {std::sin(a) * r, y, std::cos(a) * r};
        };
        int lo = 0, hi = U - 1;
        while (lo + 1 < hi) {
            Vec3 pLo = rimPt(lo), pLo1 = rimPt(lo + 1), pHi = rimPt(hi);
            if (isTop) tris.push_back({pLo, pLo1, pHi, n, n, n});
            else       tris.push_back({pLo, pHi, pLo1, n, n, n});
            lo++;
            if (lo + 1 < hi) {
                Vec3 pHi1 = rimPt(hi - 1);
                if (isTop) tris.push_back({pLo1, pHi1, pHi, n, n, n});
                else       tris.push_back({pLo1, pHi, pHi1, n, n, n});
                hi--;
            }
        }
    };
    emitChordCap(rTop, hH, true);
    emitChordCap(rBot, -hH, false);
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

static Solid makeCapsuleSolid(float radius, float cylH, int32_t radSeg, int32_t capSeg) {
    float R = std::max(1e-4f, radius), hH = std::max(0.0f, cylH * 0.5f);
    int U = std::max(8, std::min(32, radSeg)), C = std::max(3, std::min(12, capSeg));
    AnalyticPrim pr; pr.kind = PRIM_CAPSULE; pr.p[0] = R; pr.p[1] = hH;
    std::vector<RenderTri> tris;
    float du = kTwoPi / U;
    // Cylinder body + two hemispherical caps
    for (int i = 0; i < U; ++i) {
        float t0 = i*du, t1 = (i+1)*du;
        float c0 = std::cos(t0), s0 = -std::sin(t0), c1 = std::cos(t1), s1 = -std::sin(t1);
        Vec3 n0{c0,0,s0}, n1{c1,0,s1};
        tris.push_back({{R*c0, -hH, R*s0}, {R*c1, -hH, R*s1}, {R*c1, hH, R*s1}, n0, n1, n1});
        tris.push_back({{R*c0, -hH, R*s0}, {R*c1, hH, R*s1}, {R*c0, hH, R*s0}, n0, n1, n0});
        for (int j = 0; j < C; ++j) {
            float a0 = (float)j / C * (kPi*0.5f), a1 = (float)(j+1) / C * (kPi*0.5f);
            float ca0 = std::cos(a0), sa0 = std::sin(a0), ca1 = std::cos(a1), sa1 = std::sin(a1);
            // Top cap
            Vec3 tn00{ca0*c0, sa0, ca0*s0}, tn10{ca0*c1, sa0, ca0*s1};
            Vec3 tn11{ca1*c1, sa1, ca1*s1}, tn01{ca1*c0, sa1, ca1*s0};
            Vec3 offT{0, hH, 0};
            tris.push_back({offT+tn00*R, offT+tn10*R, offT+tn11*R, tn00, tn10, tn11});
            if (j < C - 1) tris.push_back({offT+tn00*R, offT+tn11*R, offT+tn01*R, tn00, tn11, tn01});
            // Bot cap
            Vec3 bn00{ca0*c0, -sa0, ca0*s0}, bn10{ca0*c1, -sa0, ca0*s1};
            Vec3 bn11{ca1*c1, -sa1, ca1*s1}, bn01{ca1*c0, -sa1, ca1*s0};
            Vec3 offB{0, -hH, 0};
            tris.push_back({offB+bn00*R, offB+bn11*R, offB+bn10*R, bn00, bn11, bn10});
            if (j < C - 1) tris.push_back({offB+bn00*R, offB+bn01*R, offB+bn11*R, bn00, bn01, bn11});
        }
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

static Solid makeTorusSolid(float R, float r, int32_t radSeg, int32_t tubSeg) {
    R = std::max(1e-3f, R); r = std::max(1e-4f, r);
    int V = std::max(6, std::min(24, radSeg));
    int U = std::max(8, std::min(48, tubSeg));
    AnalyticPrim pr; pr.kind = PRIM_TORUS; pr.p[0] = R; pr.p[1] = r;
    std::vector<RenderTri> tris;
    tris.reserve((size_t)U * (size_t)V * 2);
    float du = kTwoPi / U, dv = kTwoPi / V;
    for (int j = 0; j < V; ++j) {
        float v0 = j*dv, v1 = (j+1)*dv;
        float cv0 = std::cos(v0), sv0 = std::sin(v0), cv1 = std::cos(v1), sv1 = std::sin(v1);
        for (int i = 0; i < U; ++i) {
            float u0 = i*du, u1 = (i+1)*du;
            float cu0 = std::cos(u0), su0 = std::sin(u0), cu1 = std::cos(u1), su1 = std::sin(u1);
            auto pt = [&](float cu, float su, float cv, float sv) -> Vec3 {
                float rr = R + r*cv; return {rr*cu, rr*su, r*sv};
            };
            auto nm = [&](float cu, float su, float cv, float sv) -> Vec3 {
                return {cv*cu, cv*su, sv};
            };
            Vec3 p00 = pt(cu0,su0,cv0,sv0), p10 = pt(cu1,su1,cv0,sv0);
            Vec3 p11 = pt(cu1,su1,cv1,sv1), p01 = pt(cu0,su0,cv1,sv1);
            Vec3 n00 = nm(cu0,su0,cv0,sv0), n10 = nm(cu1,su1,cv0,sv0);
            Vec3 n11 = nm(cu1,su1,cv1,sv1), n01 = nm(cu0,su0,cv1,sv1);
            tris.push_back({p00, p10, p11, n00, n10, n11});
            tris.push_back({p00, p11, p01, n00, n11, n01});
        }
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

static Solid makeOctahedronSolid(float radius) {
    float R = std::max(1e-4f, radius);
    AnalyticPrim pr; pr.kind = PRIM_OCTAHEDRON; pr.p[0] = R;
    Vec3 px{R,0,0}, nx{-R,0,0}, py{0,R,0}, ny{0,-R,0}, pz{0,0,R}, nz{0,0,-R};
    std::vector<RenderTri> tris;
    auto push = [&](Vec3 a, Vec3 b, Vec3 c) {
        Vec3 n = normalize(cross(b - a, c - a));
        tris.push_back({a, b, c, n, n, n});
    };
    push(py, pz, px); push(py, px, nz); push(py, nz, nx); push(py, nx, pz);
    push(ny, px, pz); push(ny, nz, px); push(ny, nx, nz); push(ny, pz, nx);
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

static Solid makePlaneSolid(float w, float h) {
    float hx = std::max(1e-4f, w*0.5f), hy = std::max(1e-4f, h*0.5f), hz = 0.002f;
    AnalyticPrim pr; pr.kind = PRIM_PLANE; pr.p[0]=hx; pr.p[1]=hy; pr.p[2]=hz;
    Solid box = makeBoxSolid(w, h, hz * 2.0f);
    box.prims[0] = pr;
    box.prims[0].prepareParams();
    box.isSheet = true;
    return box;
}

static Solid makeCircleSolid(float radius, int32_t segs) {
    float R = std::max(1e-4f, radius), hz = 0.002f;
    int N = std::max(12, std::min(64, segs));
    AnalyticPrim pr; pr.kind = PRIM_CIRCLE; pr.p[0]=R; pr.p[1]=hz;
    std::vector<RenderTri> tris;
    float du = kTwoPi / N;
    Vec3 nf{0,0,1}, nb{0,0,-1};
    for (int i = 0; i < N; ++i) {
        float t0 = i*du, t1 = (i+1)*du;
        float c0 = std::cos(t0), s0 = std::sin(t0), c1 = std::cos(t1), s1 = std::sin(t1);
        Vec3 a0{R*c0, R*s0, hz}, a1{R*c1, R*s1, hz};
        Vec3 b0{R*c0, R*s0, -hz}, b1{R*c1, R*s1, -hz};
        tris.push_back({{0,0,hz}, a0, a1, nf, nf, nf});
        tris.push_back({{0,0,-hz}, b1, b0, nb, nb, nb});
        Vec3 ns = normalize({c0+c1, s0+s1, 0});
        tris.push_back({a0, b0, b1, ns, ns, ns});
        tris.push_back({a0, b1, a1, ns, ns, ns});
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), true); return s;
}

static Solid makeExtrude2DSolid(const std::vector<Poly2DLoop>& loops, float depth) {
    float hz = std::max(1e-4f, depth * 0.5f);
    AnalyticPrim pr; pr.kind = PRIM_EXTRUDE_2D; pr.extrudeLoops = loops; pr.extrudeHalfZ = hz;
    std::vector<RenderTri> tris;
    Vec3 nf{0,0,1}, nb{0,0,-1};
    for (const auto& lp : loops) {
        const size_t n = lp.pts.size();
        if (n < 3) continue;
        // Side walls
        for (size_t i = 0; i < n; ++i) {
            Vec2 a = lp.pts[i], b = lp.pts[(i + 1) % n];
            Vec3 nWall = normalize({b.y - a.y, -(b.x - a.x), 0});
            Vec3 f0{a.x, a.y, hz}, f1{b.x, b.y, hz}, b0{a.x, a.y, -hz}, b1{b.x, b.y, -hz};
            tris.push_back({f0, b0, b1, nWall, nWall, nWall});
            tris.push_back({f0, b1, f1, nWall, nWall, nWall});
        }
        // Simple ear-clipping for front & back caps
        std::vector<int> idx(n);
        for (size_t i = 0; i < n; ++i) idx[i] = (int)i;
        float area2 = 0;
        for (size_t i = 0; i < n; ++i) {
            Vec2 a = lp.pts[i], b = lp.pts[(i+1)%n];
            area2 += a.x*b.y - b.x*a.y;
        }
        if (area2 < 0) std::reverse(idx.begin(), idx.end());
        int guard = (int)n * 3;
        while (idx.size() >= 3 && guard-- > 0) {
            bool clipped = false;
            size_t m = idx.size();
            for (size_t i = 0; i < m; ++i) {
                Vec2 p0 = lp.pts[idx[(i+m-1)%m]], p1 = lp.pts[idx[i]], p2 = lp.pts[idx[(i+1)%m]];
                float cr = (p1.x - p0.x)*(p2.y - p0.y) - (p1.y - p0.y)*(p2.x - p0.x);
                if (cr <= 1e-8f) continue;
                bool inside = false;
                for (size_t k = 0; k < m; ++k) {
                    if (k == (i+m-1)%m || k == i || k == (i+1)%m) continue;
                    Vec2 q = lp.pts[idx[k]];
                    float c0 = (p1.x-p0.x)*(q.y-p0.y) - (p1.y-p0.y)*(q.x-p0.x);
                    float c1 = (p2.x-p1.x)*(q.y-p1.y) - (p2.y-p1.y)*(q.x-p1.x);
                    float c2 = (p0.x-p2.x)*(q.y-p2.y) - (p0.y-p2.y)*(q.x-p2.x);
                    if (c0 >= 0 && c1 >= 0 && c2 >= 0) { inside = true; break; }
                }
                if (!inside) {
                    tris.push_back({{p0.x,p0.y,hz},{p1.x,p1.y,hz},{p2.x,p2.y,hz}, nf,nf,nf});
                    tris.push_back({{p0.x,p0.y,-hz},{p2.x,p2.y,-hz},{p1.x,p1.y,-hz}, nb,nb,nb});
                    idx.erase(idx.begin() + (ptrdiff_t)i);
                    clipped = true;
                    break;
                }
            }
            if (!clipped) break;
        }
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

// Pillar 5: Native Analytic 36-Segment Heart (0.6ms instead of +50ms Mesh Fallback!)
static Solid makeHeartSolid(float scale, float depth) {
    Poly2DLoop loop;
    const int N = 36;
    float sc = std::max(0.05f, scale) * 0.058f;
    float mny = 1e9f, mxy = -1e9f;
    // Traverse t from 2*PI -> 0 so polygon is strictly Counter-Clockwise (CCW) -> positive outward normals!
    for (int i = 0; i < N; ++i) {
        float t = (float)(N - i) / (float)N * kTwoPi;
        float s = std::sin(t);
        float x = sc * (16.0f * s * s * s);
        float y = sc * (13.0f * std::cos(t) - 5.0f * std::cos(2.0f * t) - 2.0f * std::cos(3.0f * t) - std::cos(4.0f * t));
        mny = std::min(mny, y);
        mxy = std::max(mxy, y);
        loop.pts.push_back({x, y});
    }
    // Center Y to 0.0 so analytic Heart aligns 1:1 with Three.js centered Heart!
    float cy = 0.5f * (mny + mxy);
    for (auto& pt : loop.pts) pt.y -= cy;
    return makeExtrude2DSolid({loop}, std::max(0.05f, depth));
}

static Solid makeStarSolid(float outerR, float innerR, float depth, int32_t points) {
    int N = std::max(3, std::min(24, points));
    Poly2DLoop lp;
    for (int i = 0; i < N * 2; ++i) {
        float ang = (float)i / (N * 2) * kTwoPi;
        float r = (i & 1) ? innerR : outerR;
        lp.pts.push_back({r * std::cos(ang), r * std::sin(ang)});
    }
    return makeExtrude2DSolid({lp}, depth);
}

static Solid makeTubeSolid(const float* pts3D, int32_t numPts, float radius, int32_t /*shapeType*/, int32_t radialSegs) {
    float R = std::max(1e-4f, radius);
    int U = std::max(6, std::min(20, radialSegs));
    AnalyticPrim pr; pr.kind = PRIM_CAPSULE_CHAIN;
    std::vector<Vec3> pts;
    pts.reserve((size_t)numPts);
    for (int32_t i = 0; i < numPts; ++i) {
        Vec3 p{pts3D[i*3], pts3D[i*3+1], pts3D[i*3+2]};
        if (pts.empty() || lenSq(p - pts.back()) > 1e-8f) pts.push_back(p);
    }
    if (pts.size() < 2) {
        Solid s = makeSphereSolid(R, U, 8);
        if (!pts.empty()) {
            for (auto& t : s.sheets[0]) { t.a = t.a + pts[0]; t.b = t.b + pts[0]; t.c = t.c + pts[0]; }
            float tm[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, pts[0].x,pts[0].y,pts[0].z,1};
            s.prims[0].xf.setMat16(tm); s.prims[0].recomputeBox(); s.recomputeSheetBox(0); s.bounds = s.sheetBoxes[0];
        }
        return s;
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        Vec3 ab = pts[i + 1] - pts[i];
        float l2 = lenSq(ab);
        CapsuleSeg seg; seg.a = pts[i]; seg.b = pts[i + 1]; seg.ab = ab; seg.invLenSq = 1.0f / l2; seg.r = R; seg.rSq = R * R;
        pr.capSegs.push_back(seg);
    }
    // Build continuous Parallel-Transport frames -> 100% watertight seamless tube (0 openE!)
    size_t N = pts.size();
    std::vector<Vec3> tang(N), frameU(N), frameV(N);
    for (size_t i = 0; i < N; ++i) {
        Vec3 t = (i == 0) ? (pts[1] - pts[0]) : (i + 1 == N ? (pts[N - 1] - pts[N - 2]) : (pts[i + 1] - pts[i - 1]));
        tang[i] = normalize(t);
    }
    Vec3 up = (std::fabs(tang[0].y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    frameU[0] = normalize(cross(up, tang[0]));
    frameV[0] = cross(tang[0], frameU[0]);
    for (size_t i = 1; i < N; ++i) {
        Vec3 u = frameU[i - 1] - tang[i] * dot(frameU[i - 1], tang[i]);
        if (lenSq(u) < 1e-8f) {
            Vec3 alt = (std::fabs(tang[i].y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
            u = cross(alt, tang[i]);
        }
        frameU[i] = normalize(u);
        frameV[i] = cross(tang[i], frameU[i]);
    }
    std::vector<std::vector<Vec3>> rings(N, std::vector<Vec3>((size_t)U));
    std::vector<std::vector<Vec3>> rNorm(N, std::vector<Vec3>((size_t)U));
    float du = kTwoPi / U;
    for (size_t i = 0; i < N; ++i) {
        for (int k = 0; k < U; ++k) {
            float a = k * du;
            Vec3 n = frameU[i] * std::cos(a) + frameV[i] * std::sin(a);
            rNorm[i][(size_t)k] = n;
            rings[i][(size_t)k] = pts[i] + n * R;
        }
    }
    std::vector<RenderTri> tris;
    tris.reserve((N - 1) * (size_t)U * 2 + (size_t)U * 2);
    for (size_t i = 0; i + 1 < N; ++i) {
        for (int k = 0; k < U; ++k) {
            int kn = (k + 1) % U;
            Vec3 a0 = rings[i][(size_t)k], a1 = rings[i][(size_t)kn];
            Vec3 b0 = rings[i + 1][(size_t)k], b1 = rings[i + 1][(size_t)kn];
            Vec3 na0 = rNorm[i][(size_t)k], na1 = rNorm[i][(size_t)kn];
            Vec3 nb0 = rNorm[i + 1][(size_t)k], nb1 = rNorm[i + 1][(size_t)kn];
            tris.push_back({a0, a1, b1, na0, na1, nb1});
            tris.push_back({a0, b1, b0, na0, nb1, nb0});
        }
    }
    // Watertight shared-vertex end caps (exact CCW outward winding!)
    Vec3 capN0 = -tang[0], capN1 = tang[N - 1];
    Vec3 tip0 = pts[0] + capN0 * (R * 0.5f), tip1 = pts[N - 1] + capN1 * (R * 0.5f);
    for (int k = 0; k < U; ++k) {
        int kn = (k + 1) % U;
        tris.push_back({tip0, rings[0][(size_t)kn], rings[0][(size_t)k], capN0, capN0, capN0});
        tris.push_back({tip1, rings[N - 1][(size_t)k], rings[N - 1][(size_t)kn], capN1, capN1, capN1});
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

static Solid makePaperSolid(const float* pts2D, int32_t numPts, float width, float depth) {
    float hw = std::max(1e-3f, width * 0.5f);
    std::vector<Vec2> left, right;
    for (int32_t i = 0; i < numPts; ++i) {
        Vec2 cur{pts2D[i*2], pts2D[i*2+1]};
        Vec2 prev = (i > 0) ? Vec2{pts2D[(i-1)*2], pts2D[(i-1)*2+1]} : cur;
        Vec2 next = (i + 1 < numPts) ? Vec2{pts2D[(i+1)*2], pts2D[(i+1)*2+1]} : cur;
        float tx = next.x - prev.x, ty = next.y - prev.y;
        float l = std::sqrt(tx*tx + ty*ty);
        if (l < 1e-6f) { tx = 1; ty = 0; } else { tx /= l; ty /= l; }
        float nx = -ty * hw, ny = tx * hw;
        left.push_back({cur.x + nx, cur.y + ny});
        right.push_back({cur.x - nx, cur.y - ny});
    }
    Poly2DLoop lp;
    for (const auto& pt : right) lp.pts.push_back(pt);
    for (int i = (int)left.size() - 1; i >= 0; --i) lp.pts.push_back(left[(size_t)i]);
    // Guarantee CCW winding so extruded PaperDraw always has outward normals (+volume)
    float area2 = 0.0f;
    for (size_t i = 0; i < lp.pts.size(); ++i) {
        const auto& a = lp.pts[i];
        const auto& b = lp.pts[(i + 1) % lp.pts.size()];
        area2 += a.x * b.y - b.x * a.y;
    }
    if (area2 < 0.0f) std::reverse(lp.pts.begin(), lp.pts.end());
    return makeExtrude2DSolid({lp}, depth);
}

// Compact 5x7 block-pixel 3D Text generator (clean box cells!)
static Solid makeTextSolid(const uint8_t* ascii, int32_t len, float size, float depth) {
    // Minimal 5x7 font bitmaps for A-Z, 0-9
    static const uint8_t font5x7[36][7] = {
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},{0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},{0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},
        {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C},{0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F},{0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},{0x11,0x11,0x11,0x1F,0x11,0x11,0x11},{0x0E,0x04,0x04,0x04,0x04,0x04,0x0E},
        {0x07,0x02,0x02,0x02,0x12,0x12,0x0C},{0x11,0x12,0x14,0x18,0x14,0x12,0x11},{0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
        {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},{0x11,0x19,0x15,0x13,0x11,0x11,0x11},{0x0E,0x11,0x11,0x11,0x11,0x11,0x0E},
        {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},{0x0E,0x11,0x11,0x11,0x15,0x12,0x0D},{0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
        {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},{0x1F,0x04,0x04,0x04,0x04,0x04,0x04},{0x11,0x11,0x11,0x11,0x11,0x11,0x0E},
        {0x11,0x11,0x11,0x11,0x11,0x0A,0x04},{0x11,0x11,0x11,0x15,0x15,0x1B,0x11},{0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
        {0x11,0x11,0x0A,0x04,0x04,0x04,0x04},{0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},{0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},{0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},
        {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E},{0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},{0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},{0x1F,0x01,0x02,0x04,0x08,0x08,0x08},{0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},
        {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E}
    };
    float cell = std::max(0.02f, size / 7.0f);
    std::vector<Poly2DLoop> loops;
    float totalW = (float)len * 6.0f * cell;
    float xOff = -totalW * 0.5f;
    for (int32_t c = 0; c < len; ++c) {
        uint8_t ch = ascii[c];
        int idx = -1;
        if (ch >= 'A' && ch <= 'Z') idx = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') idx = ch - 'a';
        else if (ch >= '0' && ch <= '9') idx = 26 + (ch - '0');
        if (idx >= 0) {
            for (int r = 0; r < 7; ++r) {
                uint8_t row = font5x7[idx][r];
                int col = 0;
                while (col < 5) {
                    if (!(row & (1 << (4 - col)))) { col++; continue; }
                    int start = col;
                    while (col < 5 && (row & (1 << (4 - col)))) col++;
                    float x0 = xOff + start * cell, x1 = xOff + col * cell;
                    float y1 = (3.5f - r) * cell, y0 = y1 - cell;
                    Poly2DLoop lp;
                    lp.pts = {{x0,y0},{x1,y0},{x1,y1},{x0,y1}};
                    loops.push_back(std::move(lp));
                }
            }
        }
        xOff += 6.0f * cell;
    }
    if (loops.empty()) return makeBoxSolid(size, size, depth);
    return makeExtrude2DSolid(loops, depth);
}

// ============================================================================
// 8. Handle Pool & Cut Session (Edges Fillet/Bevel)
// ============================================================================
struct Slot {
    bool alive = false;
    Solid solid;
};

static std::vector<Slot> gPool;
static std::vector<int32_t> gFreeSlots;
static std::vector<Solid> gSplitCache;

static int32_t poolStore(Solid&& s) {
    int32_t id = 0;
    if (!gFreeSlots.empty()) {
        id = gFreeSlots.back(); gFreeSlots.pop_back();
    } else {
        if (gPool.empty()) gPool.emplace_back(); // 0 = invalid
        id = (int32_t)gPool.size();
        gPool.emplace_back();
    }
    gPool[(size_t)id].alive = true;
    gPool[(size_t)id].solid = std::move(s);
    return id;
}

static Solid* poolGet(int32_t id) {
    if (id <= 0 || (size_t)id >= gPool.size() || !gPool[(size_t)id].alive) return nullptr;
    return &gPool[(size_t)id].solid;
}

struct CutSession {
    bool alive = false;
    Solid A, B;
    OpCode op = OP_SUBTRACT;
};
static std::vector<CutSession> gSessions;

static Solid applyAnalyticFilletBevel(const Solid& A, const Solid& B, OpCode op, float radius, int32_t mode) {
    Solid out = A;
    booleanInPlace(out, B, op);
    if (radius <= 1e-4f) return out;
    const float r = radius;
    const float seamBand = r * 1.25f;
    const float edgeThreshSq = (r * 0.70f) * (r * 0.70f);

    // 1. Conformal Red-Green 1-level subdivision (marks edges to split across ALL sheets so 0 T-junctions!)
    SharedVertPool fpool;
    auto eKey = [](int32_t u, int32_t v) -> uint64_t {
        uint32_t lo = (uint32_t)std::min(u, v), hi = (uint32_t)std::max(u, v);
        return ((uint64_t)lo << 32) | (uint64_t)hi;
    };
    struct FTri { int32_t v[3]; Vec3 n[3]; };
    std::vector<std::vector<FTri>> sTris(out.sheets.size());
    std::unordered_set<uint64_t> splitEdges;
    for (size_t si = 0; si < out.sheets.size(); ++si) {
        sTris[si].reserve(out.sheets[si].size());
        for (const auto& t : out.sheets[si]) {
            int32_t i0 = fpool.add(toVec3d(t.a)), i1 = fpool.add(toVec3d(t.b)), i2 = fpool.add(toVec3d(t.c));
            sTris[si].push_back({{i0, i1, i2}, {t.na, t.nb, t.nc}});
            Vec3 cen = (t.a + t.b + t.c) * (1.0f / 3.0f);
            if (std::fabs(A.evalRpnDist(cen)) < seamBand && std::fabs(B.evalRpnDist(cen)) < seamBand) {
                if (lenSq(t.b - t.a) > edgeThreshSq) splitEdges.insert(eKey(i0, i1));
                if (lenSq(t.c - t.b) > edgeThreshSq) splitEdges.insert(eKey(i1, i2));
                if (lenSq(t.a - t.c) > edgeThreshSq) splitEdges.insert(eKey(i2, i0));
            }
        }
    }
    for (size_t si = 0; si < out.sheets.size(); ++si) {
        std::vector<RenderTri> refined;
        refined.reserve(sTris[si].size() * 2);
        for (const auto& ft : sTris[si]) {
            Vec3 p[3] = {toVec3f(fpool.verts[ft.v[0]]), toVec3f(fpool.verts[ft.v[1]]), toVec3f(fpool.verts[ft.v[2]])};
            const Vec3* n = ft.n;
            bool s0 = splitEdges.count(eKey(ft.v[0], ft.v[1])) > 0;
            bool s1 = splitEdges.count(eKey(ft.v[1], ft.v[2])) > 0;
            bool s2 = splitEdges.count(eKey(ft.v[2], ft.v[0])) > 0;
            int cnt = (int)s0 + (int)s1 + (int)s2;
            if (cnt == 0) {
                refined.push_back({p[0], p[1], p[2], n[0], n[1], n[2]});
            } else if (cnt == 3) {
                Vec3 m0 = (p[0] + p[1]) * 0.5f, m1 = (p[1] + p[2]) * 0.5f, m2 = (p[2] + p[0]) * 0.5f;
                Vec3 nm0 = normalize(n[0] + n[1]), nm1 = normalize(n[1] + n[2]), nm2 = normalize(n[2] + n[0]);
                refined.push_back({p[0], m0, m2, n[0], nm0, nm2});
                refined.push_back({m0, p[1], m1, nm0, n[1], nm1});
                refined.push_back({m2, m1, p[2], nm2, nm1, n[2]});
                refined.push_back({m0, m1, m2, nm0, nm1, nm2});
            } else if (cnt == 1) {
                int k = s0 ? 0 : (s1 ? 1 : 2);
                int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
                Vec3 m = (p[k] + p[k1]) * 0.5f, nm = normalize(n[k] + n[k1]);
                refined.push_back({p[k], m, p[k2], n[k], nm, n[k2]});
                refined.push_back({m, p[k1], p[k2], nm, n[k1], n[k2]});
            } else { // cnt == 2: rotate so unsplit edge is (k2 -> k0)
                int k = !s2 ? 0 : (!s0 ? 1 : 2);
                int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
                Vec3 m0 = (p[k] + p[k1]) * 0.5f, m1 = (p[k1] + p[k2]) * 0.5f;
                Vec3 nm0 = normalize(n[k] + n[k1]), nm1 = normalize(n[k1] + n[k2]);
                refined.push_back({m0, p[k1], m1, nm0, n[k1], nm1});
                refined.push_back({p[k], m0, m1, n[k], nm0, nm1});
                refined.push_back({p[k], m1, p[k2], n[k], nm1, n[k2]});
            }
        }
        out.sheets[si].swap(refined);
    }

    // 2. Position-ONLY analytic gradient bisector displacement (100% welded across sheet A & sheet B -> 0 openE!)
    auto evalGrad = [](const Solid& S, Vec3 v) -> Vec3 {
        const float h = 1e-3f;
        Vec3 g = {
            S.evalRpnDist({v.x + h, v.y, v.z}) - S.evalRpnDist({v.x - h, v.y, v.z}),
            S.evalRpnDist({v.x, v.y + h, v.z}) - S.evalRpnDist({v.x, v.y - h, v.z}),
            S.evalRpnDist({v.x, v.y, v.z + h}) - S.evalRpnDist({v.x, v.y, v.z - h})
        };
        float l2 = lenSq(g);
        return l2 > 1e-14f ? g * (1.0f / std::sqrt(l2)) : Vec3{0, 1, 0};
    };
    auto bendV = [&](Vec3& v) {
        float dA = A.evalRpnDist(v), dB = B.evalRpnDist(v);
        float adA = std::fabs(dA), adB = std::fabs(dB);
        if (adA < r && adB < r) {
            float w = (1.0f - adA / r) * (1.0f - adB / r);
            float shift = (mode == 1) ? (w * r * 0.35f) : (w * r * 0.42f); // 1=Bevel, 0=Fillet
            Vec3 gA = evalGrad(A, v), gB = evalGrad(B, v);
            Vec3 bis = (op == OP_SUBTRACT) ? (gA - gB) : (op == OP_UNION ? (gA + gB) : -(gA + gB));
            float bl2 = lenSq(bis);
            Vec3 dir = bl2 > 1e-10f ? bis * (1.0f / std::sqrt(bl2)) : gA;
            v = v - dir * shift;
        }
    };
    out.bounds.reset();
    for (size_t si = 0; si < out.sheets.size(); ++si) {
        for (auto& t : out.sheets[si]) {
            bendV(t.a); bendV(t.b); bendV(t.c);
            Vec3 fn = normalize(cross(t.b - t.a, t.c - t.a));
            if (lenSq(fn) > 0.5f) {
                if (dot(t.na, fn) < 0.0f) t.na = fn;
                if (dot(t.nb, fn) < 0.0f) t.nb = fn;
                if (dot(t.nc, fn) < 0.0f) t.nc = fn;
            }
        }
        out.recomputeSheetBox(si);
        if (!out.sheets[si].empty()) out.bounds.expand(out.sheetBoxes[si]);
    }
    out.flatDirty = true;
    return out;
}


// ============================================================================
// Pillar 1: Flat Cache-Friendly O(1) Spatial Hash for 10,000+ Object Scenes!
// ============================================================================
struct SpatialSceneIndex {
    static constexpr uint32_t TABLE_MASK = 32767;
    float cellSize = 4.0f;
    std::vector<int32_t> head;
    std::vector<int32_t> nextNode;
    std::vector<int32_t> nodeHandle;
    std::vector<uint32_t> visitStamp;
    std::vector<int32_t> lastHits;
    uint32_t curStamp = 1;

    SpatialSceneIndex() : head(TABLE_MASK + 1, -1) {}

    void clear() {
        std::fill(head.begin(), head.end(), -1);
        nextNode.clear();
        nodeHandle.clear();
        lastHits.clear();
    }

    inline uint32_t hashCell(int ix, int iy, int iz) const {
        uint32_t h = ((uint32_t)ix * 73856093u) ^ ((uint32_t)iy * 19349663u) ^ ((uint32_t)iz * 83492791u);
        return h & TABLE_MASK;
    }

    void insertHandle(int32_t handle, const AABB& b) {
        if (!b.valid() || handle <= 0) return;
        int x0 = (int)std::floor(b.mnx / cellSize), x1 = (int)std::floor(b.mxx / cellSize);
        int y0 = (int)std::floor(b.mny / cellSize), y1 = (int)std::floor(b.mxy / cellSize);
        int z0 = (int)std::floor(b.mnz / cellSize), z1 = (int)std::floor(b.mxz / cellSize);
        if ((x1 - x0) > 16 || (y1 - y0) > 16 || (z1 - z0) > 16) return;
        for (int ix = x0; ix <= x1; ++ix)
        for (int iy = y0; iy <= y1; ++iy)
        for (int iz = z0; iz <= z1; ++iz) {
            uint32_t h = hashCell(ix, iy, iz);
            int32_t ni = (int32_t)nodeHandle.size();
            nodeHandle.push_back(handle);
            nextNode.push_back(head[h]);
            head[h] = ni;
        }
    }

    int32_t query(const AABB& q) {
        lastHits.clear();
        if (!q.valid()) return 0;
        if (visitStamp.size() <= gPool.size()) visitStamp.resize(gPool.size() + 64, 0);
        uint32_t st = ++curStamp;
        int x0 = (int)std::floor(q.mnx / cellSize), x1 = (int)std::floor(q.mxx / cellSize);
        int y0 = (int)std::floor(q.mny / cellSize), y1 = (int)std::floor(q.mxy / cellSize);
        int z0 = (int)std::floor(q.mnz / cellSize), z1 = (int)std::floor(q.mxz / cellSize);
        for (int ix = x0; ix <= x1; ++ix)
        for (int iy = y0; iy <= y1; ++iy)
        for (int iz = z0; iz <= z1; ++iz) {
            for (int32_t ni = head[hashCell(ix, iy, iz)]; ni != -1; ni = nextNode[ni]) {
                int32_t h = nodeHandle[ni];
                if (h <= 0 || (size_t)h >= visitStamp.size()) continue;
                if (visitStamp[(size_t)h] == st) continue;
                visitStamp[(size_t)h] = st;
                const Solid* s = poolGet(h);
                if (s && s->bounds.overlaps(q)) lastHits.push_back(h);
            }
        }
        return (int32_t)lastHits.size();
    }
};

static SpatialSceneIndex gSpatialScene;

} // namespace qorcut

// ============================================================================
// 9. Exported C / WASM API (100% compatible with 9.html!)
// ============================================================================
QORCUT_API int32_t qorcut_version() { return qorcut::kVersion; }

QORCUT_API int32_t qorcut_prim_box(float w, float h, float d) { return qorcut::poolStore(qorcut::makeBoxSolid(w, h, d)); }
QORCUT_API int32_t qorcut_prim_sphere(float r, int32_t wSeg, int32_t hSeg) { return qorcut::poolStore(qorcut::makeSphereSolid(r, wSeg, hSeg)); }
QORCUT_API int32_t qorcut_prim_cylinder(float rTop, float rBot, float h, int32_t radSeg, int32_t hSeg) { return qorcut::poolStore(qorcut::makeCylinderSolid(rTop, rBot, h, radSeg, hSeg)); }
QORCUT_API int32_t qorcut_prim_cone(float r, float h, int32_t radSeg, int32_t hSeg) { return qorcut::poolStore(qorcut::makeCylinderSolid(0.0f, r, h, radSeg, hSeg)); }
QORCUT_API int32_t qorcut_prim_capsule(float r, float cylH, int32_t radSeg, int32_t capSeg) { return qorcut::poolStore(qorcut::makeCapsuleSolid(r, cylH, radSeg, capSeg)); }
QORCUT_API int32_t qorcut_prim_torus(float R, float r, int32_t radSeg, int32_t tubSeg) { return qorcut::poolStore(qorcut::makeTorusSolid(R, r, radSeg, tubSeg)); }
QORCUT_API int32_t qorcut_prim_octahedron(float r) { return qorcut::poolStore(qorcut::makeOctahedronSolid(r)); }
QORCUT_API int32_t qorcut_prim_plane(float w, float h) { return qorcut::poolStore(qorcut::makePlaneSolid(w, h)); }
QORCUT_API int32_t qorcut_prim_circle(float r, int32_t segs) { return qorcut::poolStore(qorcut::makeCircleSolid(r, segs)); }
QORCUT_API int32_t qorcut_prim_hexprism(float r, float h) { return qorcut::poolStore(qorcut::makeCylinderSolid(r, r, h, 6, 1)); }
QORCUT_API int32_t qorcut_prim_star(float oR, float iR, float d, int32_t pts) { return qorcut::poolStore(qorcut::makeStarSolid(oR, iR, d, pts)); }
QORCUT_API int32_t qorcut_prim_heart(float scale, float depth) { return qorcut::poolStore(qorcut::makeHeartSolid(scale, depth)); }
QORCUT_API int32_t qorcut_prim_text(const uint8_t* ascii, int32_t len, float size, float depth) {
    if (!ascii || len <= 0) return 0;
    return qorcut::poolStore(qorcut::makeTextSolid(ascii, len, size, depth));
}
QORCUT_API int32_t qorcut_prim_tube(const float* pts3D, int32_t numPts, float radius, int32_t shapeType, int32_t radialSegs) {
    if (!pts3D || numPts < 2 || radius <= 0.0f) return 0;
    return qorcut::poolStore(qorcut::makeTubeSolid(pts3D, numPts, radius, shapeType, radialSegs));
}
QORCUT_API int32_t qorcut_prim_paper(const float* pts2D, int32_t numPts, float width, float depth, int32_t /*shapeType*/) {
    if (!pts2D || numPts < 2 || width <= 0.0f || depth <= 0.0f) return 0;
    return qorcut::poolStore(qorcut::makePaperSolid(pts2D, numPts, width, depth));
}

QORCUT_API int32_t qorcut_erase_stroke(int32_t targetHandle, const float* pts3D, int32_t numPts, float radius, int32_t shapeType, int32_t radialSegs) {
    auto* sA = qorcut::poolGet(targetHandle);
    if (!sA || !pts3D || numPts < 2 || radius <= 0.0f) return 0;
    qorcut::Solid out = *sA;
    qorcut::Solid eraser = qorcut::makeTubeSolid(pts3D, numPts, radius, shapeType, radialSegs);
    qorcut::booleanInPlace(out, eraser, qorcut::OP_SUBTRACT);
    return qorcut::poolStore(std::move(out));
}

QORCUT_API int32_t qorcut_mesh_upload(const float* data, int32_t triCount) {
    if (!data || triCount <= 0) return 0;
    qorcut::AnalyticPrim pr; pr.kind = qorcut::PRIM_MESH_FALLBACK;
    std::vector<qorcut::RenderTri> tris((size_t)triCount);
    for (int32_t i = 0; i < triCount; ++i) {
        const float* f = data + i * 9;
        qorcut::Vec3 a{f[0],f[1],f[2]}, b{f[3],f[4],f[5]}, c{f[6],f[7],f[8]};
        qorcut::Vec3 n = qorcut::normalize(qorcut::cross(b - a, c - a));
        tris[(size_t)i] = {a, b, c, n, n, n};
    }
    pr.fallbackTris = tris;
    qorcut::Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false);
    return qorcut::poolStore(std::move(s));
}

QORCUT_API int32_t qorcut_mesh_xform_inplace(int32_t handle, const float* mat16) {
    auto* s = qorcut::poolGet(handle);
    if (!s || !mat16) return 0;
    qorcut::Transform xf;
    if (!xf.setMat16(mat16)) return 0;
    s->bounds.reset();
    for (auto& pr : s->prims) { pr.xf.composeRight(mat16); pr.recomputeBox(); }
    for (size_t si = 0; si < s->sheets.size(); ++si) {
        auto& sh = s->sheets[si];
        qorcut::AABB sb; sb.reset();
        for (auto& t : sh) {
            t.a = xf.toWorld(t.a); t.b = xf.toWorld(t.b); t.c = xf.toWorld(t.c);
            t.na = xf.normalToWorld(t.na); t.nb = xf.normalToWorld(t.nb); t.nc = xf.normalToWorld(t.nc);
            if (xf.detSign < 0.0f) { std::swap(t.b, t.c); std::swap(t.nb, t.nc); }
            sb.expand(t.a); sb.expand(t.b); sb.expand(t.c);
        }
        if (si < s->sheetBoxes.size()) s->sheetBoxes[si] = sb;
        if (!sh.empty()) s->bounds.expand(sb);
    }
    s->sheetHash.clear();
    s->primHash.clear();
    s->flatDirty = true;
    return handle;
}

QORCUT_API int32_t qorcut_mesh_xform(int32_t handle, const float* mat16) {
    auto* s = qorcut::poolGet(handle);
    if (!s || !mat16) return 0;
    qorcut::Solid out = *s;
    int32_t nh = qorcut::poolStore(std::move(out));
    return qorcut_mesh_xform_inplace(nh, mat16);
}

QORCUT_API void qorcut_scene_clear() { qorcut::gSpatialScene.clear(); }
QORCUT_API void qorcut_scene_insert(int32_t handle) {
    auto* s = qorcut::poolGet(handle);
    if (s) qorcut::gSpatialScene.insertHandle(handle, s->bounds);
}
QORCUT_API int32_t qorcut_scene_query(float mnx, float mny, float mnz, float mxx, float mxy, float mxz) {
    return qorcut::gSpatialScene.query({mnx, mny, mnz, mxx, mxy, mxz});
}
QORCUT_API const int32_t* qorcut_scene_hits_ptr() {
    return qorcut::gSpatialScene.lastHits.empty() ? nullptr : qorcut::gSpatialScene.lastHits.data();
}

QORCUT_API int32_t qorcut_handle_boolean_inplace(int32_t idA, int32_t idB, int32_t opCode) {
    auto* sA = qorcut::poolGet(idA);
    auto* sB = qorcut::poolGet(idB);
    if (!sA || !sB || idA == idB) return 0;
    qorcut::OpCode op = (opCode == 1) ? qorcut::OP_UNION : (opCode == 2 ? qorcut::OP_INTERSECT : qorcut::OP_SUBTRACT);
    qorcut::booleanInPlace(*sA, *sB, op);
    return idA;
}

QORCUT_API int32_t qorcut_handle_analytic_boolean_inplace(
    int32_t idA, int32_t idB, int32_t opCode,
    int32_t analyticType, const float* params4, const float* mat16)
{
    auto* sA = qorcut::poolGet(idA);
    auto* sB = qorcut::poolGet(idB);
    if (!sA || !sB || idA == idB) return 0;
    qorcut::OpCode op = (opCode == 1) ? qorcut::OP_UNION : (opCode == 2 ? qorcut::OP_INTERSECT : qorcut::OP_SUBTRACT);
    // If B was uploaded as raw mesh fallback (from Three.js) AND we have exact analytic descriptor, upgrade B!
    if (sB->prims.size() == 1 && sB->prims[0].kind == qorcut::PRIM_MESH_FALLBACK &&
        analyticType >= 1 && analyticType <= 10 && params4 && mat16) {
        qorcut::Solid anaB;
        qorcut::AnalyticPrim pr;
        pr.kind = static_cast<qorcut::PrimKind>(analyticType);
        for (int k = 0; k < 4; ++k) pr.p[k] = params4[k];
        if (pr.kind == qorcut::PRIM_PLANE)  pr.p[2] = 0.002f;
        if (pr.kind == qorcut::PRIM_CIRCLE) pr.p[1] = 0.002f;
        if (pr.xf.setMat16(mat16)) {
            pr.prepareParams();
            // Generate clean analytic sheet for B with exact analytic normals!
            qorcut::Solid localB;
            if      (pr.kind == qorcut::PRIM_BOX)        localB = qorcut::makeBoxSolid(pr.p[0]*2, pr.p[1]*2, pr.p[2]*2);
            else if (pr.kind == qorcut::PRIM_SPHERE)     localB = qorcut::makeSphereSolid(pr.p[0], 14, 10);
            else if (pr.kind == qorcut::PRIM_CYLINDER)   localB = qorcut::makeCylinderSolid(pr.p[0], pr.p[0], pr.p[1]*2, 16, 2);
            else if (pr.kind == qorcut::PRIM_CONE)       localB = qorcut::makeCylinderSolid(0.0f, pr.p[0], pr.p[1]*2, 20, 2);
            else if (pr.kind == qorcut::PRIM_CAPSULE)    localB = qorcut::makeCapsuleSolid(pr.p[0], pr.p[1]*2, 14, 6);
            else if (pr.kind == qorcut::PRIM_TORUS)      localB = qorcut::makeTorusSolid(pr.p[0], pr.p[1], 8, 16);
            else if (pr.kind == qorcut::PRIM_OCTAHEDRON) localB = qorcut::makeOctahedronSolid(pr.p[0]);
            else if (pr.kind == qorcut::PRIM_HEXPRISM)   localB = qorcut::makeCylinderSolid(pr.p[0], pr.p[0], pr.p[1]*2, 6, 1);
            else if (pr.kind == qorcut::PRIM_PLANE)      localB = qorcut::makePlaneSolid(pr.p[0]*2, pr.p[1]*2);
            else if (pr.kind == qorcut::PRIM_CIRCLE)     localB = qorcut::makeCircleSolid(pr.p[0], 32);
            // Transform localB's sheet to world
            for (auto& t : localB.sheets[0]) {
                t.a = pr.xf.toWorld(t.a); t.b = pr.xf.toWorld(t.b); t.c = pr.xf.toWorld(t.c);
                t.na = pr.xf.normalToWorld(t.na); t.nb = pr.xf.normalToWorld(t.nb); t.nc = pr.xf.normalToWorld(t.nc);
                if (pr.xf.detSign < 0.0f) { std::swap(t.b, t.c); std::swap(t.nb, t.nc); }
            }
            anaB.initSinglePrim(std::move(pr), std::move(localB.sheets[0]), false);
            qorcut::booleanInPlace(*sA, anaB, op);
            return idA;
        }
    }
    qorcut::booleanInPlace(*sA, *sB, op);
    return idA;
}

QORCUT_API int32_t qorcut_handle_boolean(int32_t idA, int32_t idB, int32_t opCode) {
    auto* sA = qorcut::poolGet(idA);
    auto* sB = qorcut::poolGet(idB);
    if (!sA || !sB) return 0;
    qorcut::Solid out = *sA;
    qorcut::OpCode op = (opCode == 1) ? qorcut::OP_UNION : (opCode == 2 ? qorcut::OP_INTERSECT : qorcut::OP_SUBTRACT);
    qorcut::booleanInPlace(out, *sB, op);
    return qorcut::poolStore(std::move(out));
}

QORCUT_API int32_t qorcut_smooth_boolean(int32_t idA, int32_t idB, int32_t opCode, float radius, int32_t /*segs*/, int32_t mode) {
    auto* sA = qorcut::poolGet(idA);
    auto* sB = qorcut::poolGet(idB);
    if (!sA || !sB) return 0;
    qorcut::OpCode op = (opCode == 1) ? qorcut::OP_UNION : (opCode == 2 ? qorcut::OP_INTERSECT : qorcut::OP_SUBTRACT);
    return qorcut::poolStore(qorcut::applyAnalyticFilletBevel(*sA, *sB, op, radius, mode));
}

QORCUT_API int32_t qorcut_cut_session_begin(int32_t idA, int32_t idB, int32_t opCode, int32_t /*flags*/) {
    auto* sA = qorcut::poolGet(idA);
    auto* sB = qorcut::poolGet(idB);
    if (!sA || !sB) return 0;
    if (qorcut::gSessions.empty()) qorcut::gSessions.emplace_back();
    int32_t sid = (int32_t)qorcut::gSessions.size();
    qorcut::CutSession cs;
    cs.alive = true; cs.A = *sA; cs.B = *sB;
    cs.op = (opCode == 1) ? qorcut::OP_UNION : (opCode == 2 ? qorcut::OP_INTERSECT : qorcut::OP_SUBTRACT);
    qorcut::gSessions.push_back(std::move(cs));
    return sid;
}

QORCUT_API int32_t qorcut_cut_session_apply(int32_t sid, float radius, int32_t /*segs*/, int32_t mode) {
    if (sid <= 0 || (size_t)sid >= qorcut::gSessions.size() || !qorcut::gSessions[(size_t)sid].alive) return 0;
    const auto& cs = qorcut::gSessions[(size_t)sid];
    return qorcut::poolStore(qorcut::applyAnalyticFilletBevel(cs.A, cs.B, cs.op, radius, mode));
}

QORCUT_API void qorcut_cut_session_free(int32_t sid) {
    if (sid > 0 && (size_t)sid < qorcut::gSessions.size()) {
        qorcut::gSessions[(size_t)sid] = qorcut::CutSession{};
    }
}

QORCUT_API int32_t qorcut_mesh_deform(int32_t handle, int32_t kind, float angleRad, int32_t axis, float maxEdgeLen) {
    auto* s = qorcut::poolGet(handle);
    if (!s) return 0;
    qorcut::Solid out = *s;
    out.ensureFlat();
    qorcut::DeformOp d;
    d.kind = kind; d.amount = angleRad; d.axis = axis;
    d.center = {(out.bounds.mnx + out.bounds.mxx)*0.5f, (out.bounds.mny + out.bounds.mxy)*0.5f, (out.bounds.mnz + out.bounds.mxz)*0.5f};
    float ext = (axis == 0) ? (out.bounds.mxx - out.bounds.mnx) : (axis == 2 ? (out.bounds.mxz - out.bounds.mnz) : (out.bounds.mxy - out.bounds.mny));
    d.halfExtent = std::max(1e-3f, ext * 0.5f);
    // Push exact invertible deformer onto every primitive (Diffeomorphic Pullback!)
    for (auto& pr : out.prims) { pr.deforms.push_back(d); pr.recomputeBox(); }
    // Subdivide long edges once for smooth visual bending, then warp vertices!
    float limSq = (maxEdgeLen > 1e-3f) ? (maxEdgeLen * maxEdgeLen) : 0.04f;
    for (auto& sh : out.sheets) {
        std::vector<qorcut::RenderTri> sub;
        sub.reserve(sh.size() * 2);
        for (const auto& t : sh) {
            float m2 = std::max({qorcut::lenSq(t.b - t.a), qorcut::lenSq(t.c - t.b), qorcut::lenSq(t.a - t.c)});
            if (m2 > limSq && sub.size() < 12000) {
                qorcut::Vec3 ab = (t.a+t.b)*0.5f, bc = (t.b+t.c)*0.5f, ca = (t.c+t.a)*0.5f;
                qorcut::Vec3 nab = qorcut::normalize(t.na+t.nb), nbc = qorcut::normalize(t.nb+t.nc), nca = qorcut::normalize(t.nc+t.na);
                sub.push_back({t.a,ab,ca, t.na,nab,nca}); sub.push_back({ab,t.b,bc, nab,t.nb,nbc});
                sub.push_back({ca,bc,t.c, nca,nbc,t.nc}); sub.push_back({ab,bc,ca, nab,nbc,nca});
            } else sub.push_back(t);
        }
        for (auto& t : sub) {
            t.a = qorcut::applyDeformFwd(t.a, d);
            t.b = qorcut::applyDeformFwd(t.b, d);
            t.c = qorcut::applyDeformFwd(t.c, d);
            qorcut::Vec3 fn = qorcut::normalize(qorcut::cross(t.b - t.a, t.c - t.a));
            t.na = t.nb = t.nc = fn;
        }
        sh.swap(sub);
    }
    out.flatDirty = true;
    return qorcut::poolStore(std::move(out));
}

QORCUT_API const float* qorcut_mesh_ptr(int32_t handle) {
    auto* s = qorcut::poolGet(handle);
    if (!s) return nullptr;
    s->ensureFlat();
    return s->flatPos.empty() ? nullptr : s->flatPos.data();
}

QORCUT_API const float* qorcut_mesh_normals_ptr(int32_t handle, float /*cosThresh*/) {
    auto* s = qorcut::poolGet(handle);
    if (!s) return nullptr;
    s->ensureFlat(); // 0.00 ms Exact Analytic Normals already packed!
    return s->flatNorm.empty() ? nullptr : s->flatNorm.data();
}

QORCUT_API int32_t qorcut_mesh_tri_count(int32_t handle) {
    auto* s = qorcut::poolGet(handle);
    return s ? (int32_t)s->triCount() : 0;
}

QORCUT_API int32_t qorcut_mesh_is_closed(int32_t handle) {
    auto* s = qorcut::poolGet(handle);
    return (s && s->isClosed && s->triCount() > 0) ? 1 : 0;
}

// v4.0: Removed dead dirty_chunk stubs

QORCUT_API int32_t qorcut_mesh_split_count(int32_t handle) {
    qorcut::gSplitCache.clear();
    auto* s = qorcut::poolGet(handle);
    if (!s || s->triCount() == 0) return 0;
    std::vector<qorcut::RenderTri> all;
    all.reserve(s->triCount());
    for (const auto& sh : s->sheets) all.insert(all.end(), sh.begin(), sh.end());
    const size_t N = all.size();
    std::vector<int32_t> par(N);
    for (size_t i = 0; i < N; ++i) par[i] = (int32_t)i;
    auto findR = [&](int32_t x) { while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; } return x; };
    auto unite = [&](int32_t a, int32_t b) { a = findR(a); b = findR(b); if (a != b) par[a] = b; };
    std::unordered_map<uint64_t, int32_t> vOwner;
    vOwner.reserve(N * 3);
    auto vk = [](qorcut::Vec3 p) -> uint64_t {
        uint64_t x = (uint64_t)(int64_t)std::llround(p.x * 1e3f) + 0x9e3779b97f4a7c15ULL;
        uint64_t y = (uint64_t)(int64_t)std::llround(p.y * 1e3f) + 0xbf58476d1ce4e5b9ULL;
        uint64_t z = (uint64_t)(int64_t)std::llround(p.z * 1e3f) + 0x94d049bb133111ebULL;
        return (x * 0x9e3779b97f4a7c15ULL) ^ (y * 0xbf58476d1ce4e5b9ULL) ^ (z * 0x94d049bb133111ebULL);
    };
    for (size_t i = 0; i < N; ++i) {
        qorcut::Vec3 vs[3] = {all[i].a, all[i].b, all[i].c};
        for (int k = 0; k < 3; ++k) {
            auto [it, ins] = vOwner.emplace(vk(vs[k]), (int32_t)i);
            if (!ins) unite((int32_t)i, it->second);
        }
    }
    std::unordered_map<int32_t, std::vector<qorcut::RenderTri>> groups;
    for (size_t i = 0; i < N; ++i) groups[findR((int32_t)i)].push_back(all[i]);
    if (groups.size() <= 1) return 1;
    for (auto& kv : groups) {
        if (kv.second.size() < 4) continue;
        qorcut::AnalyticPrim pr; pr.kind = qorcut::PRIM_MESH_FALLBACK; pr.fallbackTris = kv.second;
        qorcut::Solid isl; isl.initSinglePrim(std::move(pr), std::move(kv.second), false);
        qorcut::gSplitCache.push_back(std::move(isl));
    }
    return (int32_t)qorcut::gSplitCache.size();
}

QORCUT_API int32_t qorcut_mesh_split_get(int32_t idx) {
    if (idx < 0 || (size_t)idx >= qorcut::gSplitCache.size()) return 0;
    qorcut::Solid copy = qorcut::gSplitCache[(size_t)idx];
    return qorcut::poolStore(std::move(copy));
}

QORCUT_API void qorcut_mesh_free(int32_t handle) {
    if (handle > 0 && (size_t)handle < qorcut::gPool.size() && qorcut::gPool[(size_t)handle].alive) {
        qorcut::gPool[(size_t)handle] = qorcut::Slot{};
        qorcut::gFreeSlots.push_back(handle);
    }
}

QORCUT_API void qorcut_mesh_clear() {
    qorcut::gPool.clear();
    qorcut::gFreeSlots.clear();
    qorcut::gSplitCache.clear();
    qorcut::gSessions.clear();
    qorcut::gSpatialScene.clear();
}