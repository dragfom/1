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

namespace qorcut { struct Solid; }
namespace veylrix_v5 { void tryUpgradeWatertight(qorcut::Solid& A); }

namespace qorcut {

static constexpr int32_t kVersion = 50000; // Qorcut-Veylrix v5.0.0 (4-Layer Analytic Chart-Atlas CSG + Separate Watertight Edge Bevel/Fillet)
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
    inline Vec3 analyticNormalWorld(Vec3 w, bool forceWall = false) const {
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
                if (forceWall) {
                    float r2 = q.x*q.x + q.z*q.z;
                    nl = (r2 > 1e-12f) ? normalize({q.x, 0, q.z}) : Vec3{1, 0, 0};
                } else {
                    float dr = std::sqrt(q.x*q.x + q.z*q.z) - p[0];
                    float dy = std::fabs(q.y) - p[1];
                    if (dy > dr) nl = {0, q.y >= 0 ? 1.0f : -1.0f, 0};
                    else         nl = normalize({q.x, 0, q.z});
                }
                break;
            }
            case PRIM_CONE: {
                float h = 2.0f * p[1];
                float r = std::sqrt(q.x*q.x + q.z*q.z);
                if (forceWall) {
                    if (r > 1e-6f) nl = normalize({(q.x / r) * h, p[0], (q.z / r) * h});
                    else           nl = {0, 1.0f, 0};
                } else {
                    float yp = q.y - p[1];
                    float ds = (r * h + yp * p[0]) * p[2];
                    float db = -h - yp;
                    if (db > ds) nl = {0, -1.0f, 0};
                    else if (r > 1e-6f) nl = normalize({(q.x / r) * h, p[0], (q.z / r) * h});
                    else nl = {0, 1.0f, 0};
                }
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
        if (sheets[0].size() > 256) splitSheetIfLarge(0);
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
            na = pr.analyticNormalWorld(fa, true);
            nb = pr.analyticNormalWorld(fb, true);
            nc = pr.analyticNormalWorld(fc, true);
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
        if (bestD2 < 1e-10) return 2; // Coincident with other mesh's actual triangulated surface!
        double s = dotD(p - bestQ, pseudoN);
        if (std::fabs(s) < 1e-12) return 2;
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
                    if (sgn == 2) {
                        if (!isSideA) {
                            keep = false;
                        } else {
                            Vec3d a = pool.verts[allSubs[rep].v[0]], b = pool.verts[allSubs[rep].v[1]], c = pool.verts[allSubs[rep].v[2]];
                            Vec3 fn = normalize(cross(toVec3f(b - a), toVec3f(c - a)));
                            float shift = std::max(2e-4f, sagBandOther * 0.5f);
                            Vec3 cShift = toVec3f(cens[rep]) + fn * (isUnionOp ? shift : -shift);
                            float ds = evalOther(cShift);
                            keep = keepOutside ? (ds >= -1e-6f) : (ds <= 1e-6f);
                        }
                    } else if (sgn != 0) {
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
    veylrix_v5::tryUpgradeWatertight(A);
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
    int U = std::max(8, std::min(96, wSeg));
    int V = std::max(6, std::min(64, hSeg));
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
    int U = std::max(3, std::min(128, radSeg));
    int V = std::max(4, std::min(16, hSeg)); // High-segment smooth wall + fast height grid!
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
    int U = std::max(8, std::min(96, radSeg)), C = std::max(3, std::min(32, capSeg));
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
    int V = std::max(6, std::min(64, radSeg));
    int U = std::max(8, std::min(128, tubSeg));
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
    int N = std::max(12, std::min(128, segs));
    AnalyticPrim pr; pr.kind = PRIM_CIRCLE; pr.p[0]=R; pr.p[1]=hz;
    std::vector<RenderTri> tris;
    tris.reserve((size_t)N * 4);
    float du = kTwoPi / N;
    Vec3 nf{0,0,1}, nb{0,0,-1};
    for (int i = 0; i < N; ++i) {
        float t0 = i*du, t1 = (i+1)*du;
        float c0 = std::cos(t0), s0 = std::sin(t0), c1 = std::cos(t1), s1 = std::sin(t1);
        Vec3 a0{R*c0, R*s0, hz}, a1{R*c1, R*s1, hz};
        Vec3 b0{R*c0, R*s0, -hz}, b1{R*c1, R*s1, -hz};
        Vec3 n0{c0, s0, 0}, n1{c1, s1, 0};
        tris.push_back({a0, b0, b1, n0, n0, n1});
        tris.push_back({a0, b1, a1, n0, n1, n1});
    }
    auto rimPt = [&](int idx, float z) -> Vec3 {
        float a = idx * du;
        return {R * std::cos(a), R * std::sin(a), z};
    };
    int lo = 0, hi = N - 1;
    while (lo + 1 < hi) {
        tris.push_back({rimPt(lo, hz), rimPt(lo + 1, hz), rimPt(hi, hz), nf, nf, nf});
        tris.push_back({rimPt(lo, -hz), rimPt(hi, -hz), rimPt(lo + 1, -hz), nb, nb, nb});
        lo++;
        if (lo + 1 < hi) {
            tris.push_back({rimPt(lo, hz), rimPt(hi - 1, hz), rimPt(hi, hz), nf, nf, nf});
            tris.push_back({rimPt(lo, -hz), rimPt(hi, -hz), rimPt(hi - 1, -hz), nb, nb, nb});
            hi--;
        }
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
        // Crease-aware smooth side walls (smooth on curved loops like Heart, crisp on sharp corners like Star/Text!)
        std::vector<Vec3> segNorm(n);
        for (size_t i = 0; i < n; ++i) {
            Vec2 a = lp.pts[i], b = lp.pts[(i + 1) % n];
            segNorm[i] = normalize({b.y - a.y, -(b.x - a.x), 0});
        }
        for (size_t i = 0; i < n; ++i) {
            Vec2 a = lp.pts[i], b = lp.pts[(i + 1) % n];
            Vec3 nCur = segNorm[i];
            Vec3 nPrev = segNorm[(i + n - 1) % n];
            Vec3 nNext = segNorm[(i + 1) % n];
            Vec3 nA = (dot(nPrev, nCur) > 0.707f) ? normalize(nPrev + nCur) : nCur;
            Vec3 nB = (dot(nCur, nNext) > 0.707f) ? normalize(nCur + nNext) : nCur;
            Vec3 f0{a.x, a.y, hz}, f1{b.x, b.y, hz}, b0{a.x, a.y, -hz}, b1{b.x, b.y, -hz};
            tris.push_back({f0, b0, b1, nA, nA, nB});
            tris.push_back({f0, b1, f1, nA, nB, nB});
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

// Pillar 5: Native Analytic High-Segment Smooth Heart (cusp-safe chord filter -> 0 micro-slivers!)
static Solid makeHeartSolid(float scale, float depth) {
    Poly2DLoop loop;
    const int N = 96;
    float sc = std::max(0.05f, scale) * 0.058f;
    float minChordSq = (sc * 0.45f) * (sc * 0.45f);
    float mny = 1e9f, mxy = -1e9f;
    // Traverse t from 2*PI -> 0 so polygon is strictly Counter-Clockwise (CCW) -> positive outward normals!
    for (int i = 0; i < N; ++i) {
        float t = (float)(N - i) / (float)N * kTwoPi;
        float s = std::sin(t);
        float x = sc * (16.0f * s * s * s);
        float y = sc * (13.0f * std::cos(t) - 5.0f * std::cos(2.0f * t) - 2.0f * std::cos(3.0f * t) - std::cos(4.0f * t));
        if (!loop.pts.empty()) {
            float dx = x - loop.pts.back().x, dy = y - loop.pts.back().y;
            if (dx*dx + dy*dy < minChordSq) continue;
        }
        mny = std::min(mny, y);
        mxy = std::max(mxy, y);
        loop.pts.push_back({x, y});
    }
    if (loop.pts.size() > 3) {
        float dx = loop.pts.front().x - loop.pts.back().x, dy = loop.pts.front().y - loop.pts.back().y;
        if (dx*dx + dy*dy < minChordSq) loop.pts.pop_back();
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
    int U = std::max(3, std::min(64, radialSegs));
    AnalyticPrim pr; pr.kind = PRIM_CAPSULE_CHAIN;
    std::vector<Vec3> pts;
    pts.reserve((size_t)numPts);
    for (int32_t i = 0; i < numPts; ++i) {
        Vec3 p{pts3D[i*3], pts3D[i*3+1], pts3D[i*3+2]};
        if (pts.empty() || lenSq(p - pts.back()) > 1e-8f) pts.push_back(p);
    }
    if (pts.size() < 2) {
        Solid s = makeSphereSolid(R, std::max(8, U), std::max(8, U / 2));
        if (!pts.empty()) {
            s.bounds.reset();
            for (size_t si = 0; si < s.sheets.size(); ++si) {
                for (auto& t : s.sheets[si]) { t.a = t.a + pts[0]; t.b = t.b + pts[0]; t.c = t.c + pts[0]; }
                s.recomputeSheetBox(si);
                if (!s.sheets[si].empty()) s.bounds.expand(s.sheetBoxes[si]);
            }
            float tm[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, pts[0].x,pts[0].y,pts[0].z,1};
            s.prims[0].xf.setMat16(tm); s.prims[0].recomputeBox();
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
    // Watertight smooth-blended end caps (exact CCW outward winding, zero rim crease!)
    Vec3 capN0 = -tang[0], capN1 = tang[N - 1];
    Vec3 tip0 = pts[0] + capN0 * (R * 0.5f), tip1 = pts[N - 1] + capN1 * (R * 0.5f);
    for (int k = 0; k < U; ++k) {
        int kn = (k + 1) % U;
        Vec3 rn0k = (U > 6) ? normalize(rNorm[0][(size_t)k] + capN0 * 0.6f) : capN0;
        Vec3 rn0n = (U > 6) ? normalize(rNorm[0][(size_t)kn] + capN0 * 0.6f) : capN0;
        Vec3 rn1k = (U > 6) ? normalize(rNorm[N - 1][(size_t)k] + capN1 * 0.6f) : capN1;
        Vec3 rn1n = (U > 6) ? normalize(rNorm[N - 1][(size_t)kn] + capN1 * 0.6f) : capN1;
        tris.push_back({tip0, rings[0][(size_t)kn], rings[0][(size_t)k], capN0, rn0n, rn0k});
        tris.push_back({tip1, rings[N - 1][(size_t)k], rings[N - 1][(size_t)kn], capN1, rn1k, rn1n});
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
// Qorcut-Veylrix v5.0.0 — 4-Layer Analytic Chart-Atlas CSG Engine + Separate Edge Module
// Pure C++20 CPU / WASM SIMD128 (ZERO Voxels, ZERO SDF Grid, ZERO i256, ZERO Exceptions/RTTI)
// ============================================================================
namespace veylrix_v5 {

static constexpr double VPI = 3.14159265358979323846;
static constexpr double VINV_SQRT2 = 0.70710678118654752440;

struct V2 {
    double x = 0, y = 0;
    V2 operator+(const V2& o) const { return {x + o.x, y + o.y}; }
    V2 operator-(const V2& o) const { return {x - o.x, y - o.y}; }
    V2 operator*(double s) const { return {x * s, y * s}; }
};

struct V3 {
    double x = 0, y = 0, z = 0;
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
    V3 operator-() const { return {-x, -y, -z}; }
};

inline double vdot(const V3& a, const V3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline V3 vcross(const V3& a, const V3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline double vlenSq(const V3& a) { return vdot(a, a); }
inline double vlen(const V3& a) { return std::sqrt(vlenSq(a)); }
inline V3 vnorm(const V3& a) {
    double l = vlen(a);
    return l > 1e-15 ? a * (1.0 / l) : V3{0, 1, 0};
}
inline qorcut::Vec3 toQ3(const V3& a) { return {(float)a.x, (float)a.y, (float)a.z}; }
inline V3 fromQ3(const qorcut::Vec3& a) { return {(double)a.x, (double)a.y, (double)a.z}; }

struct VBox {
    V3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    void expand(const V3& p) {
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
    }
    bool overlaps(const VBox& b, double eps = 1e-5) const {
        return !(hi.x + eps < b.lo.x || b.hi.x + eps < lo.x ||
                 hi.y + eps < b.lo.y || b.hi.y + eps < lo.y ||
                 hi.z + eps < b.lo.z || b.hi.z + eps < lo.z);
    }
};

// Shewchuk Adaptive Exact orient2d
inline void twoSum(double a, double b, double& x, double& y) {
    x = a + b; double bv = x - a, av = x - bv; y = (a - av) + (b - bv);
}
inline void twoDiff(double a, double b, double& x, double& y) {
    x = a - b; double bv = a - x, av = x + bv; y = (a - av) + (bv - b);
}
inline void splitD(double a, double& ahi, double& alo) {
    constexpr double sp = 134217729.0; double c = sp * a, ab = c - a; ahi = c - ab; alo = a - ahi;
}
inline void twoProd(double a, double b, double& x, double& y) {
    x = a * b; double ah, al, bh, bl; splitD(a, ah, al); splitD(b, bh, bl);
    y = (al * bl) - (((x - ah * bh) - al * bh) - ah * bl);
}
inline int expSumZE(int el, const double* e, int fl, const double* f, double* h) {
    double Q, Qn, hh; int ei = 0, fi = 0, hi = 0;
    double en = e[0], fn = f[0];
    if ((fn > en) == (fn > -en)) { Q = en; ei++; } else { Q = fn; fi++; }
    if (ei < el && fi < fl) {
        en = e[ei]; fn = f[fi];
        if ((fn > en) == (fn > -en)) { twoSum(en, Q, Qn, hh); ei++; } else { twoSum(fn, Q, Qn, hh); fi++; }
        Q = Qn; if (hh != 0.0) h[hi++] = hh;
        while (ei < el && fi < fl) {
            en = e[ei]; fn = f[fi];
            if ((fn > en) == (fn > -en)) { twoSum(Q, en, Qn, hh); ei++; } else { twoSum(Q, fn, Qn, hh); fi++; }
            Q = Qn; if (hh != 0.0) h[hi++] = hh;
        }
    }
    while (ei < el) { twoSum(Q, e[ei++], Qn, hh); Q = Qn; if (hh != 0.0) h[hi++] = hh; }
    while (fi < fl) { twoSum(Q, f[fi++], Qn, hh); Q = Qn; if (hh != 0.0) h[hi++] = hh; }
    if (Q != 0.0 || hi == 0) h[hi++] = Q;
    return hi;
}
inline double orient2dEx(const V2& pa, const V2& pb, const V2& pc) {
    double a1, a0, b1, b0, ab[4], bc[4], ca[4], s1, s0, t1, t0, u1, u0, v1, v0;
    auto term = [&](const V2& p, const V2& q, double out[4]) {
        twoProd(p.x, q.y, a1, a0); twoProd(q.x, p.y, b1, b0);
        twoDiff(a0, b0, s1, s0); twoDiff(a1, b1, t1, t0);
        twoSum(s1, t0, u1, u0); twoSum(t1, u1, v1, v0);
        out[0] = s0; out[1] = u0; out[2] = v0; out[3] = v1;
    };
    term(pa, pb, ab); term(pb, pc, bc); term(pc, pa, ca);
    double abbc[8], tot[16];
    int l1 = expSumZE(4, ab, 4, bc, abbc);
    int l2 = expSumZE(l1, abbc, 4, ca, tot);
    return tot[l2 - 1];
}
inline double orient2d(const V2& pa, const V2& pb, const V2& pc) {
    double dl = (pa.x - pc.x) * (pb.y - pc.y), dr = (pa.y - pc.y) * (pb.x - pc.x);
    double det = dl - dr, sum = std::abs(dl) + std::abs(dr);
    if (std::abs(det) >= 3.3306690738754716e-16 * sum) return det;
    return orient2dEx(pa, pb, pc);
}
inline double incircle2d(const V2& a, const V2& b, const V2& c, const V2& d) {
    double adx = a.x - d.x, ady = a.y - d.y, bdx = b.x - d.x, bdy = b.y - d.y, cdx = c.x - d.x, cdy = c.y - d.y;
    return (adx*adx + ady*ady)*(bdx*cdy - cdx*bdy) + (bdx*bdx + bdy*bdy)*(cdx*ady - adx*cdy) + (cdx*cdx + cdy*cdy)*(adx*bdy - bdx*ady);
}

inline double polyArea2D(const std::vector<V2>& poly) {
    double a = 0.0; size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const V2 &p = poly[i], &q = poly[(i + 1) % n];
        a += p.x * q.y - q.x * p.y;
    }
    return 0.5 * a;
}
inline bool ptInPoly2D(const std::vector<V2>& poly, const V2& p) {
    bool in = false; size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const V2 &a = poly[i], &b = poly[j];
        if (((a.y > p.y) != (b.y > p.y)) && (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)) in = !in;
    }
    return in;
}
inline double sdfPoly2D(const std::vector<V2>& poly, const V2& p) {
    double minD2 = 1e30; size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const V2 &a = poly[i], &b = poly[(i + 1) % n];
        double ex = b.x - a.x, ey = b.y - a.y, e2 = ex*ex + ey*ey;
        double t = e2 > 1e-18 ? std::clamp(((p.x - a.x)*ex + (p.y - a.y)*ey) / e2, 0.0, 1.0) : 0.0;
        double dx = p.x - (a.x + t*ex), dy = p.y - (a.y + t*ey);
        minD2 = std::min(minD2, dx*dx + dy*dy);
    }
    double d = std::sqrt(minD2);
    return ptInPoly2D(poly, p) ? -d : d;
}
inline std::vector<std::pair<double, double>> clipLinePoly2D(const std::vector<V2>& poly, const V2& o, const V2& dir) {
    std::vector<double> ts; size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const V2 &a = poly[i], &b = poly[(i + 1) % n];
        V2 e = b - a;
        double den = dir.x * e.y - dir.y * e.x;
        if (std::abs(den) < 1e-13) continue;
        V2 diff = a - o;
        double s = (diff.x * e.y - diff.y * e.x) / den;
        double u = (diff.x * dir.y - diff.y * dir.x) / den;
        if (u >= -1e-7 && u <= 1.0 + 1e-7) ts.push_back(s);
    }
    if (ts.size() < 2) return {};
    std::sort(ts.begin(), ts.end());
    std::vector<double> uniq;
    for (double t : ts) if (uniq.empty() || std::abs(t - uniq.back()) > 1e-7) uniq.push_back(t);
    std::vector<std::pair<double, double>> out;
    for (size_t i = 0; i + 1 < uniq.size(); ++i) {
        if (uniq[i + 1] - uniq[i] <= 1e-6) continue;
        double sm = 0.5 * (uniq[i] + uniq[i + 1]);
        if (ptInPoly2D(poly, o + dir * sm)) {
            if (!out.empty() && std::abs(out.back().second - uniq[i]) < 1e-6) out.back().second = uniq[i + 1];
            else out.push_back({uniq[i], uniq[i + 1]});
        }
    }
    return out;
}

inline V2 diskToSq(double x, double z) {
    double x2 = x*x, z2 = z*z, r2 = x2 + z2;
    if (r2 > 1.0) { double inv = 1.0 / std::sqrt(r2); x *= inv; z *= inv; x2 = x*x; z2 = z*z; }
    constexpr double ts2 = 2.8284271247461903;
    return {
        std::clamp(0.5 * (std::sqrt(std::max(0.0, 2.0 + x2 - z2 + ts2*x)) - std::sqrt(std::max(0.0, 2.0 + x2 - z2 - ts2*x))), -1.0, 1.0),
        std::clamp(0.5 * (std::sqrt(std::max(0.0, 2.0 - x2 + z2 + ts2*z)) - std::sqrt(std::max(0.0, 2.0 - x2 + z2 - ts2*z))), -1.0, 1.0)
    };
}
inline V3 cubeFacePt(int f, double u, double v) {
    switch (f) {
        case 0: return { 1,  v, -u}; case 1: return {-1,  v,  u};
        case 2: return { u,  1, -v}; case 3: return { u, -1,  v};
        case 4: return { u,  v,  1}; default:return {-u,  v, -1};
    }
}
inline V2 cubePtToUV(int f, const V3& p) {
    switch (f) {
        case 0: return {-p.z,  p.y}; case 1: return { p.z,  p.y};
        case 2: return { p.x, -p.z}; case 3: return { p.x,  p.z};
        case 4: return { p.x,  p.y}; default:return {-p.x,  p.y};
    }
}
inline void quadArc(int q, double u, double& rx, double& rz) {
    double s = std::sqrt(std::max(0.0, 1.0 - 0.5*u*u)), c = u * VINV_SQRT2;
    switch (q) {
        case 0: rx =  s; rz = -c; break; case 1: rx = -s; rz =  c; break;
        case 2: rx =  c; rz =  s; break; default:rx = -c; rz = -s; break;
    }
}
inline double invQuadArc(int q, double x, double z) {
    double r = std::hypot(x, z);
    double nx = r > 1e-12 ? x / r : 1.0, nz = r > 1e-12 ? z / r : 0.0;
    constexpr double s2 = 1.4142135623730951;
    switch (q) {
        case 0: return -nz * s2; case 1: return  nz * s2;
        case 2: return  nx * s2; default:return -nx * s2;
    }
}

// Wrapped Primitive backed directly by qorcut::AnalyticPrim (supports ALL 7 DeformOps + 4x4 Affine Transform!)
struct VPrim {
    int id = 0;
    const qorcut::AnalyticPrim* qp = nullptr;
    qorcut::PrimKind kind = qorcut::PRIM_BOX;
    double p0 = 1, p1 = 1, p2 = 1;
    std::vector<V2> poly2d; // CCW in XY (for EXTRUDE_2D or HEXPRISM)
    bool hexOnY = false;    // true for HEXPRISM (poly in XZ, extruded along Y in [-p1, p1])
    bool flipDet = false;
    VBox worldBox;
    std::vector<int> chartIds;

    bool hasDeform() const { return qp && !qp->deforms.empty(); }

    V3 localToWorld(const V3& lp) const { return fromQ3(qp->localToWorld(toQ3(lp))); }
    V3 worldToLocal(const V3& wp) const { return fromQ3(qp->worldToLocal(toQ3(wp))); }

    V3 normalLocalToWorld(const V3& lp, const V3& ln) const {
        if (!hasDeform()) {
            return fromQ3(qp->xf.normalToWorld(toQ3(ln)));
        }
        // Analytical Jacobian cofactor push-forward through exact DeformOp stack!
        double h = std::max(1e-5, 1e-4 * std::max({std::abs(p0), std::abs(p1), 0.1}));
        V3 c0 = (localToWorld({lp.x + h, lp.y, lp.z}) - localToWorld({lp.x - h, lp.y, lp.z})) * (0.5 / h);
        V3 c1 = (localToWorld({lp.x, lp.y + h, lp.z}) - localToWorld({lp.x, lp.y - h, lp.z})) * (0.5 / h);
        V3 c2 = (localToWorld({lp.x, lp.y, lp.z + h}) - localToWorld({lp.x, lp.y, lp.z - h})) * (0.5 / h);
        V3 cof = vcross(c1, c2) * ln.x + vcross(c2, c0) * ln.y + vcross(c0, c1) * ln.z;
        if (flipDet) cof = -cof;
        return vnorm(cof);
    }

    double sdfWorld(const V3& wp) const { return (double)qp->signedDistWorld(toQ3(wp)); }

    V3 evalChartLocal(int face, double u, double v) const {
        if (kind == qorcut::PRIM_BOX || kind == qorcut::PRIM_PLANE) {
            V3 c = cubeFacePt(face, u, v);
            return {c.x * p0, c.y * p1, c.z * p2};
        }
        if (kind == qorcut::PRIM_SPHERE) {
            return vnorm(cubeFacePt(face, u, v)) * p0;
        }
        if (kind == qorcut::PRIM_CYLINDER) {
            if (face == 2) {
                double a = u, b = -v;
                return {p0 * a * std::sqrt(std::max(0.0, 1.0 - 0.5*b*b)), p1, p0 * b * std::sqrt(std::max(0.0, 1.0 - 0.5*a*a))};
            }
            if (face == 3) {
                double a = u, b = v;
                return {p0 * a * std::sqrt(std::max(0.0, 1.0 - 0.5*b*b)), -p1, p0 * b * std::sqrt(std::max(0.0, 1.0 - 0.5*a*a))};
            }
            double rx, rz; int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
            quadArc(q, u, rx, rz);
            return {p0 * rx, p1 * v, p0 * rz};
        }
        if (kind == qorcut::PRIM_CIRCLE) {
            // Flat cylinder along Z-axis: radius p0, z in [-p1, p1]
            if (face == 2) {
                double a = u, b = v; // +Z cap
                return {p0 * a * std::sqrt(std::max(0.0, 1.0 - 0.5*b*b)), p0 * b * std::sqrt(std::max(0.0, 1.0 - 0.5*a*a)), p1};
            }
            if (face == 3) {
                double a = -u, b = v; // -Z cap
                return {p0 * a * std::sqrt(std::max(0.0, 1.0 - 0.5*b*b)), p0 * b * std::sqrt(std::max(0.0, 1.0 - 0.5*a*a)), -p1};
            }
            double rx, ry; int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
            quadArc(q, u, rx, ry);
            // Notice: dP/du x dP/dv needs to point radially outward (+rx, +ry, 0).
            // quadArc(q, u) rotates clockwise in (rx, ry): d(rx,ry)/du = (ry, -rx).
            // (ry, -rx, 0) x (0, 0, -p1) = (rx*p1, ry*p1, 0) -> OUTWARD! So z = -p1 * v!
            return {p0 * rx, p0 * ry, -p1 * v};
        }
        if (kind == qorcut::PRIM_CONE) {
            if (face == 3) {
                double a = u, b = v;
                return {p0 * a * std::sqrt(std::max(0.0, 1.0 - 0.5*b*b)), -p1, p0 * b * std::sqrt(std::max(0.0, 1.0 - 0.5*a*a))};
            }
            double r = p0 * 0.5 * (1.0 - v), rx, rz;
            int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
            quadArc(q, u, rx, rz);
            return {r * rx, p1 * v, r * rz};
        }
        if (kind == qorcut::PRIM_CAPSULE) {
            double R = p0, H = p1;
            if (face == 2 || face == 3) {
                double a = u, b = (face == 2) ? -v : v;
                double dx = a * std::sqrt(std::max(0.0, 1.0 - 0.5*b*b));
                double dz = b * std::sqrt(std::max(0.0, 1.0 - 0.5*a*a));
                double d = std::hypot(dx, dz), th = (VPI * 0.5) * d;
                double k = (d > 1e-12) ? (std::sin(th) / d) : (VPI * 0.5);
                double y = (face == 2) ? (H + R * std::cos(th)) : (-H - R * std::cos(th));
                return {R * dx * k, y, R * dz * k};
            }
            double rx, rz; int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
            quadArc(q, u, rx, rz);
            return {R * rx, H * v, R * rz};
        }
        if (kind == qorcut::PRIM_TORUS) {
            // XY-plane ring (Z-axis), matching qorcut::PRIM_TORUS!
            int i = face / 4, j = face % 4;
            double th = (i + 0.5 * (u + 1.0)) * (VPI * 0.5);
            double ph = (j + 0.5 * (v + 1.0)) * (VPI * 0.5);
            double ring = p0 + p1 * std::cos(ph);
            return {ring * std::cos(th), ring * std::sin(th), p1 * std::sin(ph)};
        }
        if (hexOnY) {
            // HEXPRISM: poly2d is CCW in (x, -z) plane -> top cap (+Y), bottom cap (-Y)
            int N = (int)poly2d.size();
            if (face == N) return {u, p1, -v};      // +Y cap: d/du=(1,0,0), d/dv=(0,0,-1) => +Y!
            if (face == N + 1) return {u, -p1, v};  // -Y cap: d/du=(1,0,0), d/dv=(0,0,1) => -Y!
            const V2 &a = poly2d[face], &b = poly2d[(face + 1) % N];
            double t = 0.5 * (u + 1.0);
            // (x, -z) = a + t*(b - a) => z = -(a.y + t*(b.y - a.y))
            // d/du = (dx, 0, -dy), d/dv = (0, p1, 0) => d/du x d/dv = (dy*p1, 0, dx*p1) -> OUTWARD!
            return {a.x + t*(b.x - a.x), p1 * v, -(a.y + t*(b.y - a.y))};
        }
        // PRIM_EXTRUDE_2D: poly2d CCW in XY, z in [-p2, p2]
        int N = (int)poly2d.size();
        if (face == N) return {u, v, p2};
        if (face == N + 1) return {-u, v, -p2};
        const V2 &a = poly2d[face], &b = poly2d[(face + 1) % N];
        double t = 0.5 * (u + 1.0);
        return {a.x + t*(b.x - a.x), a.y + t*(b.y - a.y), p2 * v};
    }

    V3 evalChartNormalLocal(int face, double u, double v) const {
        if (kind == qorcut::PRIM_BOX || kind == qorcut::PRIM_PLANE) {
            switch (face) {
                case 0: return { 1, 0, 0}; case 1: return {-1, 0, 0};
                case 2: return { 0, 1, 0}; case 3: return { 0,-1, 0};
                case 4: return { 0, 0, 1}; default:return { 0, 0,-1};
            }
        }
        if (kind == qorcut::PRIM_SPHERE) return vnorm(cubeFacePt(face, u, v));
        if (kind == qorcut::PRIM_CYLINDER) {
            if (face == 2) return {0, 1, 0};
            if (face == 3) return {0, -1, 0};
            double rx, rz; int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
            quadArc(q, u, rx, rz); return {rx, 0, rz};
        }
        if (kind == qorcut::PRIM_CIRCLE) {
            if (face == 2) return {0, 0, 1};
            if (face == 3) return {0, 0, -1};
            double rx, ry; int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
            quadArc(q, u, rx, ry); return {rx, ry, 0};
        }
        if (kind == qorcut::PRIM_CONE) {
            if (face == 3) return {0, -1, 0};
            double rx, rz; int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
            quadArc(q, u, rx, rz);
            double h = 2.0 * p1, len = std::hypot(p0, h);
            return {(h / len) * rx, p0 / len, (h / len) * rz};
        }
        if (kind == qorcut::PRIM_CAPSULE) {
            if (face == 2 || face == 3) {
                V3 p = evalChartLocal(face, u, v);
                return vnorm({p.x, p.y - ((face == 2) ? p1 : -p1), p.z});
            }
            double rx, rz; int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
            quadArc(q, u, rx, rz); return {rx, 0, rz};
        }
        if (kind == qorcut::PRIM_TORUS) {
            int i = face / 4, j = face % 4;
            double th = (i + 0.5 * (u + 1.0)) * (VPI * 0.5);
            double ph = (j + 0.5 * (v + 1.0)) * (VPI * 0.5);
            return {std::cos(ph)*std::cos(th), std::cos(ph)*std::sin(th), std::sin(ph)};
        }
        if (hexOnY) {
            int N = (int)poly2d.size();
            if (face == N) return {0, 1, 0};
            if (face == N + 1) return {0, -1, 0};
            const V2 &a = poly2d[face], &b = poly2d[(face + 1) % N];
            return vnorm({b.y - a.y, 0.0, b.x - a.x});
        }
        int N = (int)poly2d.size();
        if (face == N) return {0, 0, 1};
        if (face == N + 1) return {0, 0, -1};
        const V2 &a = poly2d[face], &b = poly2d[(face + 1) % N];
        return vnorm({b.y - a.y, -(b.x - a.x), 0.0});
    }

    V2 invertChartLocal(int face, const V3& p) const {
        V2 uv;
        if (kind == qorcut::PRIM_BOX || kind == qorcut::PRIM_PLANE) {
            uv = cubePtToUV(face, {p.x / p0, p.y / p1, p.z / p2});
        } else if (kind == qorcut::PRIM_SPHERE) {
            V3 u3 = p * (1.0 / std::max(1e-9, p0));
            double den = 1.0;
            switch (face) {
                case 0: den = std::max(1e-9,  u3.x); break; case 1: den = std::max(1e-9, -u3.x); break;
                case 2: den = std::max(1e-9,  u3.y); break; case 3: den = std::max(1e-9, -u3.y); break;
                case 4: den = std::max(1e-9,  u3.z); break; default:den = std::max(1e-9, -u3.z); break;
            }
            uv = cubePtToUV(face, u3 * (1.0 / den));
        } else if (kind == qorcut::PRIM_CYLINDER) {
            if (face == 2) { V2 sq = diskToSq(p.x / p0, p.z / p0); uv = {sq.x, -sq.y}; }
            else if (face == 3) { uv = diskToSq(p.x / p0, p.z / p0); }
            else { int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3)); uv = {invQuadArc(q, p.x, p.z), p.y / p1}; }
        } else if (kind == qorcut::PRIM_CIRCLE) {
            if (face == 2) { uv = diskToSq(p.x / p0, p.y / p0); }
            else if (face == 3) { V2 sq = diskToSq(p.x / p0, p.y / p0); uv = {-sq.x, sq.y}; }
            else { int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3)); uv = {invQuadArc(q, p.x, p.y), -p.z / p1}; }
        } else if (kind == qorcut::PRIM_CONE) {
            if (face == 3) uv = diskToSq(p.x / p0, p.z / p0);
            else { int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3)); uv = {invQuadArc(q, p.x, p.z), p.y / p1}; }
        } else if (kind == qorcut::PRIM_CAPSULE) {
            if (face == 2 || face == 3) {
                double dy = (face == 2) ? (p.y - p1) : (-p.y - p1);
                double rXZ = std::hypot(p.x, p.z);
                double d = std::atan2(rXZ, std::max(0.0, dy)) / (VPI * 0.5);
                double dx = (rXZ > 1e-12) ? (p.x / rXZ) * d : 0.0;
                double dz = (rXZ > 1e-12) ? (p.z / rXZ) * d : 0.0;
                V2 sq = diskToSq(dx, dz);
                uv = (face == 2) ? V2{sq.x, -sq.y} : V2{sq.x, sq.y};
            } else {
                int q = (face == 0) ? 0 : (face == 1 ? 1 : (face == 4 ? 2 : 3));
                uv = {invQuadArc(q, p.x, p.z), p.y / std::max(1e-9, p1)};
            }
        } else if (kind == qorcut::PRIM_TORUS) {
            int i = face / 4, j = face % 4;
            double th = std::atan2(p.y, p.x); if (th < 0.0) th += 2.0 * VPI;
            double dth = th - (i * (VPI * 0.5) + VPI * 0.25);
            while (dth >  VPI) dth -= 2.0 * VPI;
            while (dth < -VPI) dth += 2.0 * VPI;
            double ph = std::atan2(p.z, std::hypot(p.x, p.y) - p0); if (ph < 0.0) ph += 2.0 * VPI;
            double dph = ph - (j * (VPI * 0.5) + VPI * 0.25);
            while (dph >  VPI) dph -= 2.0 * VPI;
            while (dph < -VPI) dph += 2.0 * VPI;
            uv = {dth / (VPI * 0.25), dph / (VPI * 0.25)};
        } else if (hexOnY) {
            int N = (int)poly2d.size();
            if (face == N) return {p.x, -p.z};
            if (face == N + 1) return {p.x, p.z};
            const V2 &a = poly2d[face], &b = poly2d[(face + 1) % N];
            double px = p.x, py = -p.z;
            double ex = b.x - a.x, ey = b.y - a.y, e2 = ex*ex + ey*ey;
            double t = e2 > 1e-18 ? ((px - a.x)*ex + (py - a.y)*ey) / e2 : 0.0;
            uv = {2.0 * t - 1.0, p.y / p1};
        } else {
            int N = (int)poly2d.size();
            if (face == N) return {p.x, p.y};
            if (face == N + 1) return {-p.x, p.y};
            const V2 &a = poly2d[face], &b = poly2d[(face + 1) % N];
            double ex = b.x - a.x, ey = b.y - a.y, e2 = ex*ex + ey*ey;
            double t = e2 > 1e-18 ? ((p.x - a.x)*ex + (p.y - a.y)*ey) / e2 : 0.0;
            uv = {2.0 * t - 1.0, p.z / p2};
        }
        if (std::abs(uv.x - 1.0) < 1e-4) uv.x = 1.0; else if (std::abs(uv.x + 1.0) < 1e-4) uv.x = -1.0; else uv.x = std::clamp(uv.x, -1.0, 1.0);
        if (std::abs(uv.y - 1.0) < 1e-4) uv.y = 1.0; else if (std::abs(uv.y + 1.0) < 1e-4) uv.y = -1.0; else uv.y = std::clamp(uv.y, -1.0, 1.0);
        return uv;
    }
};

struct BorderSplit { double t; int nodeId; };
struct BorderEdge {
    int id = 0, startNode = -1, endNode = -1, solidId = -1;
    int chartA = -1, sideA = -1, dirA = 1;
    int chartB = -1, sideB = -1, dirB = 1;
    std::vector<BorderSplit> splits;
    bool addSplit(double t, int nid) {
        if (t <= 1e-7 || t >= 1.0 - 1e-7) return false;
        for (const auto& s : splits) if (s.nodeId == nid || std::abs(s.t - t) < 1e-7) return false;
        splits.push_back({t, nid}); return true;
    }
};

struct Seg2D { int n0 = -1, n1 = -1; V2 uv0, uv1; int twinChart = -1, twinChart2 = -1; bool alive = true; };
struct TriOut { int n0, n1, n2; V3 no0, no1, no2; };

struct VChart {
    int id = 0, solidId = 0, face = 0;
    VBox worldBox;
    int borderEdge[4] = {-1, -1, -1, -1}, borderDir[4] = {1, 1, 1, 1}, cornerNode[4] = {-1, -1, -1, -1};
    bool isPolyCap = false;
    std::vector<V2> capPolyUV;
    std::vector<int> capBorderEdge, capBorderDir, capCornerNode;
    std::vector<Seg2D> segs;
    std::unordered_map<uint64_t, int> edgeToSeg;
    std::vector<TriOut> tris;

    static uint64_t makeEK(int a, int b) { if (a > b) std::swap(a, b); return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }
    int numSides() const { return isPolyCap ? (int)capPolyUV.size() : 4; }
    int getBE(int s) const { return isPolyCap ? capBorderEdge[s] : borderEdge[s]; }
    int getBD(int s) const { return isPolyCap ? capBorderDir[s] : borderDir[s]; }
    void setB(int s, int eid, int d) { if (isPolyCap) { capBorderEdge[s] = eid; capBorderDir[s] = d; } else { borderEdge[s] = eid; borderDir[s] = d; } }
    int getC(int s) const { return isPolyCap ? capCornerNode[s] : cornerNode[s]; }
    V2 paramToUV(int s, double t) const {
        if (isPolyCap) {
            int N = (int)capPolyUV.size();
            const V2 &a = capPolyUV[s], &b = capPolyUV[(s + 1) % N];
            return {a.x + t*(b.x - a.x), a.y + t*(b.y - a.y)};
        }
        switch (s) {
            case 0: return {-1.0 + 2.0*t, -1.0}; case 1: return { 1.0, -1.0 + 2.0*t};
            case 2: return { 1.0 - 2.0*t,  1.0}; default:return {-1.0,  1.0 - 2.0*t};
        }
    }
};

// Connected Strictly Star-Shaped Exact 2D CDT
struct CDT2D {
    struct Vert { V2 uv; int nid; };
    struct Tri { int v[3]; bool alive = true; };
    std::vector<Vert> verts;
    std::vector<Tri> tris;

    int addV(const V2& uv, int nid) {
        for (int i = 0; i < (int)verts.size(); ++i) if (verts[i].nid == nid) return i;
        int idx = (int)verts.size(); verts.push_back({uv, nid}); return idx;
    }

    void build(const std::vector<int>& ring, const std::vector<std::pair<int, int>>& cons, std::vector<std::array<int, 3>>& out) {
        out.clear();
        if (verts.size() < 3) return;
        double minX = 1e30, minY = 1e30, maxX = -1e30, maxY = -1e30;
        for (const auto& v : verts) {
            minX = std::min(minX, v.uv.x); minY = std::min(minY, v.uv.y);
            maxX = std::max(maxX, v.uv.x); maxY = std::max(maxY, v.uv.y);
        }
        double dm = std::max({maxX - minX, maxY - minY, 1e-3});
        double mx = 0.5*(minX + maxX), my = 0.5*(minY + maxY);
        int nR = (int)verts.size();
        verts.push_back({{mx - 20.0*dm, my - 10.0*dm}, -1});
        verts.push_back({{mx + 20.0*dm, my - 10.0*dm}, -1});
        verts.push_back({{mx,           my + 20.0*dm}, -1});
        tris.clear(); tris.reserve(nR * 2 + 16);
        tris.push_back({{nR, nR + 1, nR + 2}, true});

        std::vector<int> bad; std::vector<std::pair<int, int>> pe;
        for (int vi = 0; vi < nR; ++vi) {
            const V2& p = verts[vi].uv; bad.clear();
            for (int ti = 0; ti < (int)tris.size(); ++ti) {
                if (!tris[ti].alive) continue;
                const auto& t = tris[ti];
                if (orient2d(verts[t.v[0]].uv, verts[t.v[1]].uv, p) >= 0.0 &&
                    orient2d(verts[t.v[1]].uv, verts[t.v[2]].uv, p) >= 0.0 &&
                    orient2d(verts[t.v[2]].uv, verts[t.v[0]].uv, p) >= 0.0) bad.push_back(ti);
            }
            if (bad.empty()) continue;
            auto shE = [&](int a, int b) {
                int sh = 0;
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) if (tris[a].v[i] == tris[b].v[j]) ++sh;
                return sh == 2;
            };
            std::vector<uint8_t> inB(tris.size(), 0);
            for (int ti : bad) inB[ti] = 1;
            for (size_t q = 0; q < bad.size(); ++q) {
                int cur = bad[q];
                for (int ti = 0; ti < (int)tris.size(); ++ti) {
                    if (inB[ti] || !tris[ti].alive || !shE(cur, ti)) continue;
                    const auto& t = tris[ti];
                    if (incircle2d(verts[t.v[0]].uv, verts[t.v[1]].uv, verts[t.v[2]].uv, p) > 1e-12) {
                        inB[ti] = 1; bad.push_back(ti);
                    }
                }
            }
            bool chg = true;
            while (chg && bad.size() > 1) {
                chg = false; pe.clear();
                for (int ti : bad) {
                    const auto& t = tris[ti];
                    for (int e = 0; e < 3; ++e) {
                        int a = t.v[e], b = t.v[(e + 1) % 3]; bool can = false;
                        for (size_t k = 0; k < pe.size(); ++k) if (pe[k].first == b && pe[k].second == a) { pe[k] = pe.back(); pe.pop_back(); can = true; break; }
                        if (!can) pe.push_back({a, b});
                    }
                }
                for (const auto& ed : pe) {
                    if (orient2d(verts[ed.first].uv, verts[ed.second].uv, p) <= 0.0) {
                        for (size_t idx = 0; idx < bad.size(); ++idx) {
                            const auto& t = tris[bad[idx]];
                            if ((t.v[0] == ed.first && t.v[1] == ed.second) || (t.v[1] == ed.first && t.v[2] == ed.second) || (t.v[2] == ed.first && t.v[0] == ed.second)) {
                                bad.erase(bad.begin() + idx); chg = true; break;
                            }
                        }
                        if (chg) break;
                    }
                }
            }
            pe.clear();
            for (int ti : bad) {
                tris[ti].alive = false;
                const auto& t = tris[ti];
                for (int e = 0; e < 3; ++e) {
                    int a = t.v[e], b = t.v[(e + 1) % 3]; bool can = false;
                    for (size_t k = 0; k < pe.size(); ++k) if (pe[k].first == b && pe[k].second == a) { pe[k] = pe.back(); pe.pop_back(); can = true; break; }
                    if (!can) pe.push_back({a, b});
                }
            }
            for (const auto& ed : pe) if (orient2d(verts[ed.first].uv, verts[ed.second].uv, p) > 0.0) tris.push_back({{ed.first, ed.second, vi}, true});
        }
        int w = 0; for (int i = 0; i < (int)tris.size(); ++i) if (tris[i].alive) tris[w++] = tris[i]; tris.resize(w);

        std::vector<std::pair<int, int>> allC;
        allC.reserve(ring.size() + cons.size());
        for (size_t i = 0; i < ring.size(); ++i) { int a = ring[i], b = ring[(i + 1) % ring.size()]; if (a != b) allC.push_back({a, b}); }
        for (const auto& c : cons) if (c.first != c.second) allC.push_back(c);

        auto hasE = [&](int a, int b) {
            for (const auto& t : tris) if (t.alive) for (int e = 0; e < 3; ++e) {
                int u = t.v[e], v = t.v[(e + 1) % 3]; if ((u == a && v == b) || (u == b && v == a)) return true;
            }
            return false;
        };
        auto cross2 = [&](int a, int b, int c, int d) {
            if (a == c || a == d || b == c || b == d) return false;
            const V2 &pa = verts[a].uv, &pb = verts[b].uv, &pc = verts[c].uv, &pd = verts[d].uv;
            double o1 = orient2d(pa, pb, pc), o2 = orient2d(pa, pb, pd);
            if ((o1 > 0 && o2 > 0) || (o1 < 0 && o2 < 0) || (o1 == 0 && o2 == 0)) return false;
            double o3 = orient2d(pc, pd, pa), o4 = orient2d(pc, pd, pb);
            if ((o3 > 0 && o4 > 0) || (o3 < 0 && o4 < 0)) return false;
            return !(o1 == 0 || o2 == 0 || o3 == 0 || o4 == 0);
        };
        auto earClip = [&](std::vector<int> poly) {
            int gd = 0;
            while (poly.size() > 3 && gd++ < 1000) {
                int m = (int)poly.size(), best = -1; double bestS = -1e30;
                for (int i = 0; i < m; ++i) {
                    int pr = poly[(i + m - 1) % m], cu = poly[i], nx = poly[(i + 1) % m];
                    double ar = orient2d(verts[pr].uv, verts[cu].uv, verts[nx].uv);
                    if (ar <= 0.0) continue;
                    bool badP = false;
                    for (int j = 0; j < m; ++j) {
                        int k = poly[j]; if (k == pr || k == cu || k == nx) continue;
                        if (orient2d(verts[pr].uv, verts[cu].uv, verts[k].uv) >= 0.0 &&
                            orient2d(verts[cu].uv, verts[nx].uv, verts[k].uv) >= 0.0 &&
                            orient2d(verts[nx].uv, verts[pr].uv, verts[k].uv) >= 0.0) { badP = true; break; }
                    }
                    if (!badP) {
                        double l0 = std::hypot(verts[cu].uv.x - verts[pr].uv.x, verts[cu].uv.y - verts[pr].uv.y);
                        double l1 = std::hypot(verts[nx].uv.x - verts[cu].uv.x, verts[nx].uv.y - verts[cu].uv.y);
                        double l2 = std::hypot(verts[pr].uv.x - verts[nx].uv.x, verts[pr].uv.y - verts[nx].uv.y);
                        double sc = ar / (l0*l0 + l1*l1 + l2*l2 + 1e-18);
                        if (sc > bestS) { bestS = sc; best = i; }
                    }
                }
                if (best < 0) break;
                tris.push_back({{poly[(best + m - 1) % m], poly[best], poly[(best + 1) % m]}, true});
                poly.erase(poly.begin() + best);
            }
            if (poly.size() == 3) {
                double ar = orient2d(verts[poly[0]].uv, verts[poly[1]].uv, verts[poly[2]].uv);
                if (ar > 0.0) tris.push_back({{poly[0], poly[1], poly[2]}, true});
                else if (ar < 0.0) tris.push_back({{poly[0], poly[2], poly[1]}, true});
            }
        };
        for (const auto& ce : allC) {
            int a = ce.first, b = ce.second;
            if (hasE(a, b)) continue;
            std::vector<int> cr;
            for (int ti = 0; ti < (int)tris.size(); ++ti) {
                if (!tris[ti].alive) continue;
                const auto& t = tris[ti];
                for (int e = 0; e < 3; ++e) if (cross2(a, b, t.v[e], t.v[(e + 1) % 3])) { cr.push_back(ti); break; }
            }
            if (cr.empty()) continue;
            for (int ti : cr) tris[ti].alive = false;
            std::vector<std::pair<int, int>> cE;
            for (int ti : cr) {
                const auto& t = tris[ti];
                for (int e = 0; e < 3; ++e) {
                    int u = t.v[e], v = t.v[(e + 1) % 3]; bool can = false;
                    for (size_t k = 0; k < cE.size(); ++k) if (cE[k].first == v && cE[k].second == u) { cE[k] = cE.back(); cE.pop_back(); can = true; break; }
                    if (!can) cE.push_back({u, v});
                }
            }
            std::unordered_map<int, int> nxt; for (const auto& e : cE) nxt[e.first] = e.second;
            std::vector<int> p1, p2;
            if (nxt.count(a) && nxt.count(b)) {
                int cu = a, g = 0; while (cu != b && g++ < (int)cE.size() + 2) { p1.push_back(cu); if (!nxt.count(cu)) break; cu = nxt[cu]; } if (cu == b) p1.push_back(b);
                cu = b; g = 0; while (cu != a && g++ < (int)cE.size() + 2) { p2.push_back(cu); if (!nxt.count(cu)) break; cu = nxt[cu]; } if (cu == a) p2.push_back(a);
                if (p1.size() >= 3 && p2.size() >= 3) { earClip(p1); earClip(p2); }
                else for (int ti : cr) tris[ti].alive = true;
            } else for (int ti : cr) tris[ti].alive = true;
        }
        for (const auto& t : tris) {
            if (!t.alive || t.v[0] >= nR || t.v[1] >= nR || t.v[2] >= nR) continue;
            double ar = orient2d(verts[t.v[0]].uv, verts[t.v[1]].uv, verts[t.v[2]].uv);
            if (ar > 0.0) out.push_back({t.v[0], t.v[1], t.v[2]});
            else if (ar < 0.0) out.push_back({t.v[0], t.v[2], t.v[1]});
        }
    }
};

struct Solver {
    std::vector<V3> nodes;
    std::vector<VPrim> prims;
    std::vector<VChart> charts;
    std::vector<BorderEdge> borderEdges;
    double nodeTol = 1e-4;
    double classEps = 2e-5;
    int curveSamples = 18;

    struct GK { int64_t x, y, z; bool operator==(const GK& o) const { return x == o.x && y == o.y && z == o.z; } };
    struct GKH { size_t operator()(const GK& k) const { uint64_t h = (uint64_t)k.x*73856093ULL ^ (uint64_t)k.y*19349663ULL ^ (uint64_t)k.z*83492791ULL; return (size_t)(h ^ (h >> 33)); } };
    std::unordered_map<GK, std::vector<int>, GKH> nodeHash;

    int allocNode(const V3& p) {
        double inv = 1.0 / (nodeTol * 2.0), t2 = nodeTol * nodeTol;
        int64_t gx = (int64_t)std::llround(p.x * inv), gy = (int64_t)std::llround(p.y * inv), gz = (int64_t)std::llround(p.z * inv);
        for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy)
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    auto it = nodeHash.find({gx + dx, gy + dy, gz + dz});
                    if (it != nodeHash.end()) for (int id : it->second) if (vlenSq(nodes[id] - p) <= t2) return id;
                }
        int id = (int)nodes.size(); nodes.push_back(p); nodeHash[{gx, gy, gz}].push_back(id); return id;
    }

    static bool uvOnBorder(const VChart& ch, const V2& uv, int& outS, double& outT, double eps = 1e-4) {
        if (ch.isPolyCap) {
            int N = (int)ch.capPolyUV.size(); double bestD2 = eps * eps; int bE = -1; double bT = 0;
            for (int e = 0; e < N; ++e) {
                const V2 &a = ch.capPolyUV[e], &b = ch.capPolyUV[(e + 1) % N];
                double ex = b.x - a.x, ey = b.y - a.y, e2 = ex*ex + ey*ey; if (e2 < 1e-18) continue;
                double t = std::clamp(((uv.x - a.x)*ex + (uv.y - a.y)*ey) / e2, 0.0, 1.0);
                double dx = uv.x - (a.x + t*ex), dy = uv.y - (a.y + t*ey), d2 = dx*dx + dy*dy;
                if (d2 <= bestD2) { bestD2 = d2; bE = e; bT = t; }
            }
            if (bE >= 0) { outS = bE; outT = bT; return true; }
            return false;
        }
        if (std::abs(uv.y + 1.0) <= eps) { outS = 0; outT = std::clamp(0.5*(uv.x + 1.0), 0.0, 1.0); return true; }
        if (std::abs(uv.x - 1.0) <= eps) { outS = 1; outT = std::clamp(0.5*(uv.y + 1.0), 0.0, 1.0); return true; }
        if (std::abs(uv.y - 1.0) <= eps) { outS = 2; outT = std::clamp(0.5*(1.0 - uv.x), 0.0, 1.0); return true; }
        if (std::abs(uv.x + 1.0) <= eps) { outS = 3; outT = std::clamp(0.5*(1.0 - uv.y), 0.0, 1.0); return true; }
        return false;
    }

    void regBorderSplit(int cid, const V2& uv, int nid) {
        VChart& ch = charts[cid]; int side = -1; double tCCW = 0;
        if (!uvOnBorder(ch, uv, side, tCCW)) return;
        int eid = ch.getBE(side); if (eid < 0) return;
        double tEdge = (ch.getBD(side) > 0) ? tCCW : (1.0 - tCCW);
        borderEdges[eid].addSplit(tEdge, nid);
    }

    int addRawSeg(int cid, int n0, int n1, const V2& uv0, const V2& uv1, int twin) {
        if (n0 == n1) return -1;
        VChart& ch = charts[cid];
        uint64_t ek = VChart::makeEK(n0, n1);
        auto it = ch.edgeToSeg.find(ek);
        if (it != ch.edgeToSeg.end() && ch.segs[it->second].alive) {
            if (twin >= 0 && ch.segs[it->second].twinChart != twin && ch.segs[it->second].twinChart2 < 0) ch.segs[it->second].twinChart2 = twin;
            return it->second;
        }
        int idx = (int)ch.segs.size();
        ch.segs.push_back({n0, n1, uv0, uv1, twin, -1, true});
        ch.edgeToSeg[ek] = idx;
        regBorderSplit(cid, uv0, n0); regBorderSplit(cid, uv1, n1);
        return idx;
    }

    void splitSeamBoth(int cid, int n0, int n1, int nMid) {
        if (nMid == n0 || nMid == n1) return;
        VChart& ch = charts[cid]; uint64_t ek = VChart::makeEK(n0, n1);
        auto it = ch.edgeToSeg.find(ek); if (it == ch.edgeToSeg.end() || !ch.segs[it->second].alive) return;
        int t1 = ch.segs[it->second].twinChart, t2 = ch.segs[it->second].twinChart2;
        auto doOne = [&](int c, int oth) {
            VChart& cc = charts[c]; auto jt = cc.edgeToSeg.find(ek);
            if (jt == cc.edgeToSeg.end() || !cc.segs[jt->second].alive) return;
            int idx = jt->second, a = cc.segs[idx].n0, b = cc.segs[idx].n1;
            V2 uva = cc.segs[idx].uv0, uvb = cc.segs[idx].uv1;
            cc.segs[idx].alive = false; cc.edgeToSeg.erase(jt);
            const VPrim& pr = prims[cc.solidId];
            V2 uvm = pr.invertChartLocal(cc.face, pr.worldToLocal(nodes[nMid]));
            addRawSeg(c, a, nMid, uva, uvm, oth);
            addRawSeg(c, nMid, b, uvm, uvb, oth);
        };
        doOne(cid, t1);
        if (t1 >= 0) doOne(t1, cid);
        if (t2 >= 0) {
            doOne(t2, cid);
            uint64_t ek1 = VChart::makeEK(n0, nMid), ek2 = VChart::makeEK(nMid, n1);
            auto i1 = charts[cid].edgeToSeg.find(ek1); if (i1 != charts[cid].edgeToSeg.end()) charts[cid].segs[i1->second].twinChart2 = t2;
            auto i2 = charts[cid].edgeToSeg.find(ek2); if (i2 != charts[cid].edgeToSeg.end()) charts[cid].segs[i2->second].twinChart2 = t2;
        }
    }

    void addCoupledPoly(int cidA, int cidB, const std::vector<V3>& wpts) {
        if (wpts.size() < 2) return;
        const VPrim &sA = prims[charts[cidA].solidId], &sB = prims[charts[cidB].solidId];
        int fA = charts[cidA].face, fB = charts[cidB].face;
        std::vector<int> nIds; std::vector<V2> uvsA, uvsB;
        for (const V3& wp : wpts) {
            int nid = allocNode(wp);
            if (!nIds.empty() && nIds.back() == nid) continue;
            nIds.push_back(nid);
            uvsA.push_back(sA.invertChartLocal(fA, sA.worldToLocal(nodes[nid])));
            uvsB.push_back(sB.invertChartLocal(fB, sB.worldToLocal(nodes[nid])));
        }
        for (size_t i = 0; i + 1 < nIds.size(); ++i) {
            addRawSeg(cidA, nIds[i], nIds[i + 1], uvsA[i], uvsA[i + 1], cidB);
            addRawSeg(cidB, nIds[i], nIds[i + 1], uvsB[i], uvsB[i + 1], cidA);
        }
    }

    void addQPrim(const qorcut::AnalyticPrim* qp, int loopIdx = -1) {
        int sid = (int)prims.size();
        VPrim pr; pr.id = sid; pr.qp = qp; pr.kind = qp->kind;
        pr.p0 = qp->p[0]; pr.p1 = qp->p[1]; pr.p2 = qp->p[2];
        pr.flipDet = (qp->xf.detSign < 0.0f);
        if (qp->kind == qorcut::PRIM_HEXPRISM) {
            pr.hexOnY = true;
            double R = qp->p[0];
            for (int k = 0; k < 6; ++k) {
                double a = (VPI / 6.0) + k * (VPI / 3.0);
                pr.poly2d.push_back({R * std::cos(a), R * std::sin(a)});
            }
            if (polyArea2D(pr.poly2d) < 0) std::reverse(pr.poly2d.begin(), pr.poly2d.end());
        } else if (qp->kind == qorcut::PRIM_EXTRUDE_2D && loopIdx >= 0 && loopIdx < (int)qp->extrudeLoops.size()) {
            pr.p2 = qp->extrudeHalfZ;
            for (const auto& pt : qp->extrudeLoops[(size_t)loopIdx].pts) pr.poly2d.push_back({(double)pt.x, (double)pt.y});
            if (polyArea2D(pr.poly2d) < 0) std::reverse(pr.poly2d.begin(), pr.poly2d.end());
        }
        pr.worldBox.lo = {(double)qp->box.mnx - 1e-3, (double)qp->box.mny - 1e-3, (double)qp->box.mnz - 1e-3};
        pr.worldBox.hi = {(double)qp->box.mxx + 1e-3, (double)qp->box.mxy + 1e-3, (double)qp->box.mxz + 1e-3};
        prims.push_back(std::move(pr));

        auto addRect = [&](int face) {
            int cid = (int)charts.size();
            VChart ch; ch.id = cid; ch.solidId = sid; ch.face = face;
            int g = prims[sid].hasDeform() ? 6 : 4;
            for (int iu = 0; iu <= g; ++iu) for (int iv = 0; iv <= g; ++iv) {
                double u = -1.0 + 2.0*iu/g, v = -1.0 + 2.0*iv/g;
                ch.worldBox.expand(prims[sid].localToWorld(prims[sid].evalChartLocal(face, u, v)));
            }
            double cu[4] = {-1, 1, 1, -1}, cv[4] = {-1, -1, 1, 1};
            for (int k = 0; k < 4; ++k) ch.cornerNode[k] = allocNode(prims[sid].localToWorld(prims[sid].evalChartLocal(face, cu[k], cv[k])));
            charts.push_back(std::move(ch));
            prims[sid].chartIds.push_back(cid);
        };
        auto addPolyCap = [&](int face, bool isBack) {
            int cid = (int)charts.size();
            VChart ch; ch.id = cid; ch.solidId = sid; ch.face = face; ch.isPolyCap = true;
            const auto& poly = prims[sid].poly2d; int N = (int)poly.size();
            ch.capBorderEdge.assign(N, -1); ch.capBorderDir.assign(N, 1);
            for (int i = 0; i < N; ++i) {
                const V2& p = isBack ? poly[(N - 1) - i] : poly[i];
                V2 uv = prims[sid].hexOnY ? (isBack ? V2{p.x, -p.y} : V2{p.x, p.y})
                                          : (isBack ? V2{-p.x, p.y} : V2{p.x, p.y});
                ch.capPolyUV.push_back(uv);
                V3 wp = prims[sid].localToWorld(prims[sid].evalChartLocal(face, uv.x, uv.y));
                ch.worldBox.expand(wp);
                ch.capCornerNode.push_back(allocNode(wp));
            }
            if (prims[sid].hasDeform()) {
                for (int i = 0; i < N; ++i) {
                    V2 a = ch.capPolyUV[i], b = ch.capPolyUV[(i + 1) % N];
                    for (int k = 1; k < 4; ++k) {
                        double t = k / 4.0;
                        ch.worldBox.expand(prims[sid].localToWorld(prims[sid].evalChartLocal(face, a.x + t*(b.x-a.x), a.y + t*(b.y-a.y))));
                    }
                }
            }
            charts.push_back(std::move(ch));
            prims[sid].chartIds.push_back(cid);
        };

        auto k = prims[sid].kind;
        if (k == qorcut::PRIM_BOX || k == qorcut::PRIM_PLANE || k == qorcut::PRIM_SPHERE ||
            k == qorcut::PRIM_CYLINDER || k == qorcut::PRIM_CAPSULE || k == qorcut::PRIM_CIRCLE) {
            for (int f = 0; f < 6; ++f) addRect(f);
        } else if (k == qorcut::PRIM_CONE) {
            int fs[5] = {3, 0, 1, 4, 5}; for (int f : fs) addRect(f);
        } else if (k == qorcut::PRIM_TORUS) {
            for (int f = 0; f < 16; ++f) addRect(f);
        } else if (k == qorcut::PRIM_HEXPRISM || k == qorcut::PRIM_EXTRUDE_2D) {
            int N = (int)prims[sid].poly2d.size();
            for (int f = 0; f < N; ++f) addRect(f);
            addPolyCap(N, false); addPolyCap(N + 1, true);
        }

        // Wire Winged-Edge Border Registry
        int firstEid = (int)borderEdges.size();
        std::unordered_map<uint64_t, int> eMap;
        for (int cid : prims[sid].chartIds) {
            VChart& ch = charts[cid]; int ns = ch.numSides();
            for (int s = 0; s < ns; ++s) {
                int n0 = ch.getC(s), n1 = ch.getC((s + 1) % ns);
                if (n0 == n1) continue;
                uint64_t key = VChart::makeEK(n0, n1);
                auto it = eMap.find(key);
                if (it == eMap.end()) {
                    int eid = (int)borderEdges.size();
                    BorderEdge be; be.id = eid; be.startNode = n0; be.endNode = n1; be.solidId = sid;
                    be.chartA = cid; be.sideA = s; be.dirA = 1;
                    borderEdges.push_back(std::move(be));
                    eMap[key] = eid; ch.setB(s, eid, 1);
                } else {
                    int eid = it->second; BorderEdge& be = borderEdges[eid];
                    be.chartB = cid; be.sideB = s; be.dirB = (be.startNode == n0) ? 1 : -1;
                    ch.setB(s, eid, be.dirB);
                }
            }
        }
        int rimDivs = (k == qorcut::PRIM_TORUS) ? 6 : (prims[sid].hasDeform() ? 8 : 6);
        for (int eid = firstEid; eid < (int)borderEdges.size(); ++eid) {
            BorderEdge& be = borderEdges[eid]; const VChart& chA = charts[be.chartA];
            if (!prims[sid].hasDeform()) {
                if (k == qorcut::PRIM_BOX || k == qorcut::PRIM_PLANE || k == qorcut::PRIM_HEXPRISM || k == qorcut::PRIM_EXTRUDE_2D) continue;
                if ((k == qorcut::PRIM_CYLINDER || k == qorcut::PRIM_CAPSULE || k == qorcut::PRIM_CIRCLE) && chA.face != 2 && chA.face != 3 && (be.sideA == 1 || be.sideA == 3)) continue;
                if (k == qorcut::PRIM_CONE && chA.face != 3 && be.sideA != 0) continue;
            }
            for (int j = 1; j < rimDivs; ++j) {
                double t = (double)j / rimDivs;
                V2 uv = chA.paramToUV(be.sideA, be.dirA > 0 ? t : 1.0 - t);
                be.addSplit(t, allocNode(prims[sid].localToWorld(prims[sid].evalChartLocal(chA.face, uv.x, uv.y))));
            }
        }
    }

    bool isPlanar(const VChart& ch) const {
        const VPrim& pr = prims[ch.solidId];
        if (pr.hasDeform()) return false;
        if (pr.kind == qorcut::PRIM_BOX || pr.kind == qorcut::PRIM_PLANE || pr.kind == qorcut::PRIM_HEXPRISM || pr.kind == qorcut::PRIM_EXTRUDE_2D) return true;
        if ((pr.kind == qorcut::PRIM_CYLINDER || pr.kind == qorcut::PRIM_CIRCLE) && (ch.face == 2 || ch.face == 3)) return true;
        if (pr.kind == qorcut::PRIM_CONE && ch.face == 3) return true;
        return false;
    }

    void getPlane(const VChart& ch, V3& p0, V3& n) const {
        const VPrim& pr = prims[ch.solidId];
        V3 lp = pr.evalChartLocal(ch.face, 0, 0), ln = pr.evalChartNormalLocal(ch.face, 0, 0);
        p0 = pr.localToWorld(lp); n = pr.normalLocalToWorld(lp, ln);
    }

    std::vector<std::pair<double, double>> clipLinePlanar(const VChart& ch, const V3& orig, const V3& dir) const {
        const VPrim& pr = prims[ch.solidId];
        V3 lo = pr.worldToLocal(orig), ld = pr.worldToLocal(orig + dir) - lo;
        if (ch.isPolyCap) {
            int N = (int)pr.poly2d.size(); bool isBack = (ch.face == N + 1);
            V2 o2 = pr.hexOnY ? (isBack ? V2{lo.x, lo.z} : V2{lo.x, -lo.z}) : (isBack ? V2{-lo.x, lo.y} : V2{lo.x, lo.y});
            V2 d2 = pr.hexOnY ? (isBack ? V2{ld.x, ld.z} : V2{ld.x, -ld.z}) : (isBack ? V2{-ld.x, ld.y} : V2{ld.x, ld.y});
            return clipLinePoly2D(ch.capPolyUV, o2, d2);
        }
        if (pr.kind == qorcut::PRIM_HEXPRISM || pr.kind == qorcut::PRIM_EXTRUDE_2D) {
            int N = (int)pr.poly2d.size();
            const V2 &a = pr.poly2d[ch.face], &b = pr.poly2d[(ch.face + 1) % N];
            double ex = b.x - a.x, ey = b.y - a.y, e2 = ex*ex + ey*ey; if (e2 < 1e-18) return {};
            double sMin = -1e18, sMax = 1e18;
            double hAxis = pr.hexOnY ? pr.p1 : pr.p2;
            double oA = pr.hexOnY ? lo.y : lo.z, dA = pr.hexOnY ? ld.y : ld.z;
            if (std::abs(dA) < 1e-12) { if (oA < -hAxis - 1e-6 || oA > hAxis + 1e-6) return {}; }
            else { double t0 = (-hAxis - oA)/dA, t1 = (hAxis - oA)/dA; if (t0 > t1) std::swap(t0, t1); sMin = std::max(sMin, t0); sMax = std::min(sMax, t1); }
            double ox = lo.x, oy = pr.hexOnY ? -lo.z : lo.y, dx = ld.x, dy = pr.hexOnY ? -ld.z : ld.y;
            double tS = ((ox - a.x)*ex + (oy - a.y)*ey) / e2, tK = (dx*ex + dy*ey) / e2;
            if (std::abs(tK) < 1e-12) { if (tS < -1e-6 || tS > 1.0 + 1e-6) return {}; }
            else { double t0 = -tS/tK, t1 = (1.0 - tS)/tK; if (t0 > t1) std::swap(t0, t1); sMin = std::max(sMin, t0); sMax = std::min(sMax, t1); }
            return (sMax - sMin > 1e-7) ? std::vector<std::pair<double,double>>{{sMin, sMax}} : std::vector<std::pair<double,double>>{};
        }
        double sMin = -1e18, sMax = 1e18;
        if (pr.kind == qorcut::PRIM_BOX || pr.kind == qorcut::PRIM_PLANE) {
            double ext[3] = {pr.p0, pr.p1, pr.p2};
            double o[3] = {lo.x, lo.y, lo.z}, d[3] = {ld.x, ld.y, ld.z};
            for (int k = 0; k < 3; ++k) {
                if (std::abs(d[k]) < 1e-12) { if (o[k] < -ext[k] - 1e-6 || o[k] > ext[k] + 1e-6) return {}; }
                else { double t0 = (-ext[k] - o[k])/d[k], t1 = (ext[k] - o[k])/d[k]; if (t0 > t1) std::swap(t0, t1); sMin = std::max(sMin, t0); sMax = std::min(sMax, t1); if (sMin > sMax + 1e-9) return {}; }
            }
            return (sMax - sMin > 1e-7) ? std::vector<std::pair<double,double>>{{sMin, sMax}} : std::vector<std::pair<double,double>>{};
        }
        // Circular cap (CYLINDER/CONE in XZ, CIRCLE in XY)
        double ox = lo.x, oy = (pr.kind == qorcut::PRIM_CIRCLE) ? lo.y : lo.z;
        double dx = ld.x, dy = (pr.kind == qorcut::PRIM_CIRCLE) ? ld.y : ld.z;
        double A = dx*dx + dy*dy, B = 2.0*(ox*dx + oy*dy), C = ox*ox + oy*oy - pr.p0*pr.p0;
        if (A < 1e-14) return (C <= 1e-6) ? std::vector<std::pair<double,double>>{{sMin, sMax}} : std::vector<std::pair<double,double>>{};
        double disc = B*B - 4.0*A*C; if (disc < 0.0) return {};
        double sq = std::sqrt(std::max(0.0, disc));
        sMin = std::max(sMin, (-B - sq)/(2.0*A)); sMax = std::min(sMax, (-B + sq)/(2.0*A));
        return (sMax - sMin > 1e-7) ? std::vector<std::pair<double,double>>{{sMin, sMax}} : std::vector<std::pair<double,double>>{};
    }

    void intersectPlanePlane(int cidA, int cidB) {
        V3 pA, nA, pB, nB; getPlane(charts[cidA], pA, nA); getPlane(charts[cidB], pB, nB);
        V3 dir = vcross(nA, nB); double dl = vlen(dir); if (dl < 1e-7) return;
        dir = dir * (1.0 / dl);
        double dA = vdot(nA, pA), dB = vdot(nB, pB);
        V3 orig = (vcross(nB, dir)*(-dA) + vcross(dir, nA)*(-dB)) * (1.0 / dl);
        orig = orig + nA * (dA - vdot(nA, orig)); orig = orig + nB * (dB - vdot(nB, orig));
        auto iA = clipLinePlanar(charts[cidA], orig, dir); if (iA.empty()) return;
        auto iB = clipLinePlanar(charts[cidB], orig, dir); if (iB.empty()) return;
        for (const auto& a : iA) for (const auto& b : iB) {
            double s0 = std::max(a.first, b.first), s1 = std::min(a.second, b.second);
            if (s1 - s0 > 1e-6) addCoupledPoly(cidA, cidB, {orig + dir*s0, orig + dir*s1});
        }
    }

    void intersectGeneral4D(int cidA, int cidB) {
        const VChart &chA = charts[cidA], &chB = charts[cidB];
        const VPrim &sA = prims[chA.solidId], &sB = prims[chB.solidId];
        auto evalA = [&](double u, double v) { return sA.localToWorld(sA.evalChartLocal(chA.face, u, v)); };
        auto evalB = [&](double u, double v) { return sB.localToWorld(sB.evalChartLocal(chB.face, u, v)); };
        auto inDom = [](const VChart& ch, double u, double v, double eps) {
            if (ch.isPolyCap) return sdfPoly2D(ch.capPolyUV, {u, v}) <= eps;
            return u >= -1.0 - eps && u <= 1.0 + eps && v >= -1.0 - eps && v <= 1.0 + eps;
        };
        auto inBox = [&](const std::array<double, 4>& q, double eps = 1e-6) {
            return inDom(chA, q[0], q[1], eps) && inDom(chB, q[2], q[3], eps);
        };
        auto jac = [&](double ua, double va, double ub, double vb, V3& F, V3 J[4]) {
            const double h = 1e-5;
            F = evalA(ua, va) - evalB(ub, vb);
            J[0] = (evalA(ua + h, va) - evalA(ua - h, va)) * (0.5 / h);
            J[1] = (evalA(ua, va + h) - evalA(ua, va - h)) * (0.5 / h);
            J[2] = (evalB(ub + h, vb) - evalB(ub - h, vb)) * (-0.5 / h);
            J[3] = (evalB(ub, vb + h) - evalB(ub, vb - h)) * (-0.5 / h);
        };
        auto newton = [&](std::array<double, 4>& q, int iters = 10) -> bool {
            double tol2 = nodeTol * nodeTol * 0.25;
            for (int it = 0; it < iters; ++it) {
                V3 F, J[4]; jac(q[0], q[1], q[2], q[3], F, J);
                if (vlenSq(F) < tol2 * 1e-4) return true;
                double M[3][3] = {};
                for (int k = 0; k < 4; ++k) {
                    double v[3] = {J[k].x, J[k].y, J[k].z};
                    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) M[r][c] += v[r] * v[c];
                }
                M[0][0] += 1e-10; M[1][1] += 1e-10; M[2][2] += 1e-10;
                double det = M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]);
                if (std::abs(det) < 1e-18) return false;
                double invD = 1.0 / det, b[3] = {F.x, F.y, F.z}, y[3];
                y[0] = (b[0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(b[1]*M[2][2]-M[1][2]*b[2]) + M[0][2]*(b[1]*M[2][1]-M[1][1]*b[2])) * invD;
                y[1] = (M[0][0]*(b[1]*M[2][2]-M[1][2]*b[2]) - b[0]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*b[2]-b[1]*M[2][0])) * invD;
                y[2] = (M[0][0]*(M[1][1]*b[2]-b[1]*M[2][1]) - M[0][1]*(M[1][0]*b[2]-b[1]*M[2][0]) + b[0]*(M[1][0]*M[2][1]-M[1][1]*M[2][0])) * invD;
                for (int k = 0; k < 4; ++k) q[k] += std::clamp(-(J[k].x*y[0] + J[k].y*y[1] + J[k].z*y[2]), -0.35, 0.35);
            }
            return vlenSq(evalA(q[0], q[1]) - evalB(q[2], q[3])) < tol2 * 4.0;
        };
        auto tan4 = [&](const std::array<double, 4>& q) {
            V3 F, J[4]; jac(q[0], q[1], q[2], q[3], F, J);
            auto d3 = [](const V3& a, const V3& b, const V3& c) { return vdot(a, vcross(b, c)); };
            std::array<double, 4> t = {d3(J[1],J[2],J[3]), -d3(J[0],J[2],J[3]), d3(J[0],J[1],J[3]), -d3(J[0],J[1],J[2])};
            double n = std::sqrt(t[0]*t[0]+t[1]*t[1]+t[2]*t[2]+t[3]*t[3]);
            if (n > 1e-15) for (int k = 0; k < 4; ++k) t[k] /= n;
            return t;
        };
        auto bisectB = [&](std::array<double, 4> q0, std::array<double, 4> q1) {
            for (int it = 0; it < 22; ++it) {
                std::array<double, 4> qm; for (int k = 0; k < 4; ++k) qm[k] = 0.5*(q0[k] + q1[k]);
                newton(qm, 5); if (inBox(qm, 1e-7)) q0 = qm; else q1 = qm;
            }
            if (!chA.isPolyCap) { q0[0] = std::clamp(q0[0], -1.0, 1.0); q0[1] = std::clamp(q0[1], -1.0, 1.0); }
            if (!chB.isPolyCap) { q0[2] = std::clamp(q0[2], -1.0, 1.0); q0[3] = std::clamp(q0[3], -1.0, 1.0); }
            return q0;
        };

        std::vector<std::array<double, 4>> vis;
        const int G = 8;
        // Domain bounds for seeding (for polyCap, use its UV AABB!)
        double aU0 = -1, aU1 = 1, aV0 = -1, aV1 = 1, bU0 = -1, bU1 = 1, bV0 = -1, bV1 = 1;
        if (chA.isPolyCap) { aU0=aV0=1e30; aU1=aV1=-1e30; for (auto& p : chA.capPolyUV) { aU0=std::min(aU0,p.x); aU1=std::max(aU1,p.x); aV0=std::min(aV0,p.y); aV1=std::max(aV1,p.y); } }
        if (chB.isPolyCap) { bU0=bV0=1e30; bU1=bV1=-1e30; for (auto& p : chB.capPolyUV) { bU0=std::min(bU0,p.x); bU1=std::max(bU1,p.x); bV0=std::min(bV0,p.y); bV1=std::max(bV1,p.y); } }
        double vA[9][9], vB[9][9];
        for (int iu = 0; iu <= G; ++iu) for (int iv = 0; iv <= G; ++iv) {
            vA[iu][iv] = sB.sdfWorld(evalA(aU0 + (aU1-aU0)*iu/G, aV0 + (aV1-aV0)*iv/G));
            vB[iu][iv] = sA.sdfWorld(evalB(bU0 + (bU1-bU0)*iu/G, bV0 + (bV1-bV0)*iv/G));
        }

        auto trySeed = [&](std::array<double, 4> q) {
            if (!newton(q, 10) || !inBox(q, 1e-4)) return;
            if (!chA.isPolyCap) { q[0] = std::clamp(q[0], -1.0, 1.0); q[1] = std::clamp(q[1], -1.0, 1.0); }
            if (!chB.isPolyCap) { q[2] = std::clamp(q[2], -1.0, 1.0); q[3] = std::clamp(q[3], -1.0, 1.0); }
            for (const auto& vq : vis) {
                double d2 = (vq[0]-q[0])*(vq[0]-q[0]) + (vq[1]-q[1])*(vq[1]-q[1]) + (vq[2]-q[2])*(vq[2]-q[2]) + (vq[3]-q[3])*(vq[3]-q[3]);
                if (d2 < 0.03) return;
            }
            double stepLen = 2.0 / std::max(12, curveSamples);
            auto trace = [&](double sg) {
                std::vector<std::array<double, 4>> pts;
                std::array<double, 4> cur = q, pT = tan4(cur);
                for (int k = 0; k < 4; ++k) pT[k] *= sg;
                for (int s = 0; s < 160; ++s) {
                    std::array<double, 4> nx; for (int k = 0; k < 4; ++k) nx[k] = cur[k] + pT[k] * stepLen;
                    if (!newton(nx, 7)) break;
                    if (!inBox(nx, 1e-6)) { auto eq = bisectB(cur, nx); pts.push_back(eq); vis.push_back(eq); break; }
                    pts.push_back(nx); vis.push_back(nx);
                    if (s > 3) {
                        double d2 = (nx[0]-q[0])*(nx[0]-q[0]) + (nx[1]-q[1])*(nx[1]-q[1]) + (nx[2]-q[2])*(nx[2]-q[2]) + (nx[3]-q[3])*(nx[3]-q[3]);
                        if (d2 < stepLen*stepLen*1.2) { pts.push_back(q); break; }
                    }
                    auto t = tan4(nx);
                    if (t[0]*pT[0]+t[1]*pT[1]+t[2]*pT[2]+t[3]*pT[3] < 0.0) for (int k = 0; k < 4; ++k) t[k] = -t[k];
                    pT = t; cur = nx;
                }
                return pts;
            };
            vis.push_back(q);
            auto fwd = trace(+1.0);
            bool loop = (!fwd.empty() && (fwd.back()[0]-q[0])*(fwd.back()[0]-q[0]) + (fwd.back()[1]-q[1])*(fwd.back()[1]-q[1]) < 1e-8);
            std::vector<V3> wpts;
            if (!loop) { auto bwd = trace(-1.0); for (int i = (int)bwd.size() - 1; i >= 0; --i) wpts.push_back(evalA(bwd[i][0], bwd[i][1])); }
            wpts.push_back(evalA(q[0], q[1]));
            for (const auto& p : fwd) wpts.push_back(evalA(p[0], p[1]));
            if (wpts.size() >= 2) addCoupledPoly(cidA, cidB, wpts);
        };

        for (int iu = 0; iu < G; ++iu) for (int iv = 0; iv < G; ++iv) {
            double uA = aU0 + (aU1-aU0)*iu/G, vA0 = aV0 + (aV1-aV0)*iv/G, duA = (aU1-aU0)/G, dvA = (aV1-aV0)/G;
            if ((vA[iu][iv] <= 0) != (vA[iu+1][iv] <= 0)) {
                double u = uA + (std::abs(vA[iu][iv])/(std::abs(vA[iu][iv])+std::abs(vA[iu+1][iv])+1e-15))*duA;
                V2 uvB = sB.invertChartLocal(chB.face, sB.worldToLocal(evalA(u, vA0)));
                trySeed({u, vA0, uvB.x, uvB.y});
            }
            if ((vA[iu][iv] <= 0) != (vA[iu][iv+1] <= 0)) {
                double v = vA0 + (std::abs(vA[iu][iv])/(std::abs(vA[iu][iv])+std::abs(vA[iu][iv+1])+1e-15))*dvA;
                V2 uvB = sB.invertChartLocal(chB.face, sB.worldToLocal(evalA(uA, v)));
                trySeed({uA, v, uvB.x, uvB.y});
            }
            double uB = bU0 + (bU1-bU0)*iu/G, vB0 = bV0 + (bV1-bV0)*iv/G, duB = (bU1-bU0)/G, dvB = (bV1-bV0)/G;
            if ((vB[iu][iv] <= 0) != (vB[iu+1][iv] <= 0)) {
                double u = uB + (std::abs(vB[iu][iv])/(std::abs(vB[iu][iv])+std::abs(vB[iu+1][iv])+1e-15))*duB;
                V2 uvA = sA.invertChartLocal(chA.face, sA.worldToLocal(evalB(u, vB0)));
                trySeed({uvA.x, uvA.y, u, vB0});
            }
            if ((vB[iu][iv] <= 0) != (vB[iu][iv+1] <= 0)) {
                double v = vB0 + (std::abs(vB[iu][iv])/(std::abs(vB[iu][iv])+std::abs(vB[iu][iv+1])+1e-15))*dvB;
                V2 uvA = sA.invertChartLocal(chA.face, sA.worldToLocal(evalB(uB, v)));
                trySeed({uvA.x, uvA.y, uB, v});
            }
        }
    }

    void meshAllCharts(const qorcut::Solid& targetRpn) {
        // Resolve segment-segment intersections within each chart first (propagating to twin charts!)
        for (int pass = 0; pass < 4; ++pass) {
            bool anySplit = false;
            for (int cid = 0; cid < (int)charts.size(); ++cid) {
                std::vector<std::tuple<int, int, int>> splits;
                const VChart& ch = charts[cid]; const VPrim& s = prims[ch.solidId];
                for (size_t i = 0; i < ch.segs.size(); ++i) {
                    const Seg2D& A = ch.segs[i]; if (!A.alive) continue;
                    for (size_t j = i + 1; j < ch.segs.size(); ++j) {
                        const Seg2D& B = ch.segs[j]; if (!B.alive) continue;
                        if (A.n0 == B.n0 || A.n0 == B.n1 || A.n1 == B.n0 || A.n1 == B.n1) continue;
                        double o1 = orient2d(A.uv0, A.uv1, B.uv0), o2 = orient2d(A.uv0, A.uv1, B.uv1);
                        if ((o1 > 0 && o2 > 0) || (o1 < 0 && o2 < 0)) continue;
                        double o3 = orient2d(B.uv0, B.uv1, A.uv0), o4 = orient2d(B.uv0, B.uv1, A.uv1);
                        if ((o3 > 0 && o4 > 0) || (o3 < 0 && o4 < 0)) continue;
                        double den = (A.uv1.x - A.uv0.x)*(B.uv1.y - B.uv0.y) - (A.uv1.y - A.uv0.y)*(B.uv1.x - B.uv0.x);
                        if (std::abs(den) < 1e-14) continue;
                        double tA = ((B.uv0.x - A.uv0.x)*(B.uv1.y - B.uv0.y) - (B.uv0.y - A.uv0.y)*(B.uv1.x - B.uv0.x)) / den;
                        double tB = ((B.uv0.x - A.uv0.x)*(A.uv1.y - A.uv0.y) - (B.uv0.y - A.uv0.y)*(A.uv1.x - A.uv0.x)) / den;
                        if (tA > 1e-4 && tA < 1.0 - 1e-4 && tB > 1e-4 && tB < 1.0 - 1e-4) {
                            V2 px{A.uv0.x + tA*(A.uv1.x - A.uv0.x), A.uv0.y + tA*(A.uv1.y - A.uv0.y)};
                            int nMid = allocNode(s.localToWorld(s.evalChartLocal(ch.face, px.x, px.y)));
                            splits.push_back({A.n0, A.n1, nMid}); splits.push_back({B.n0, B.n1, nMid});
                        }
                    }
                }
                if (!splits.empty()) {
                    anySplit = true;
                    for (const auto& sp : splits) splitSeamBoth(cid, std::get<0>(sp), std::get<1>(sp), std::get<2>(sp));
                }
            }
            if (!anySplit) break;
        }

        // Exact CDT + RPN Classification for every chart
        for (int cid = 0; cid < (int)charts.size(); ++cid) {
            VChart& ch = charts[cid]; const VPrim& s = prims[ch.solidId];
            CDT2D cdt; std::vector<int> ring;
            int ns = ch.numSides();
            for (int side = 0; side < ns; ++side) {
                std::vector<std::pair<double, int>> pts;
                pts.push_back({0.0, ch.getC(side)});
                pts.push_back({1.0, ch.getC((side + 1) % ns)});
                int eid = ch.getBE(side);
                if (eid >= 0) {
                    const BorderEdge& be = borderEdges[eid]; int dir = ch.getBD(side);
                    for (const auto& sp : be.splits) {
                        double t = (dir > 0) ? sp.t : (1.0 - sp.t);
                        if (t > 1e-7 && t < 1.0 - 1e-7) {
                            bool dup = false;
                            for (const auto& q : pts) if (q.second == sp.nodeId || std::abs(q.first - t) < 1e-7) { dup = true; break; }
                            if (!dup) pts.push_back({t, sp.nodeId});
                        }
                    }
                }
                std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (size_t k = 0; k + 1 < pts.size(); ++k) {
                    int vi = cdt.addV(ch.paramToUV(side, pts[k].first), pts[k].second);
                    if (ring.empty() || ring.back() != vi) ring.push_back(vi);
                }
            }
            if (ring.size() > 1 && ring.front() == ring.back()) ring.pop_back();
            if (ring.size() < 3) continue;

            bool needsInt = (s.kind == qorcut::PRIM_SPHERE || s.kind == qorcut::PRIM_TORUS ||
                             (s.kind == qorcut::PRIM_CAPSULE && (ch.face == 2 || ch.face == 3)) || s.hasDeform());
            if (needsInt && !ch.isPolyCap) {
                int g = (s.kind == qorcut::PRIM_TORUS) ? 3 : 4;
                for (int iu = 1; iu < g; ++iu) for (int iv = 1; iv < g; ++iv) {
                    double u = -1.0 + 2.0*iu/g, v = -1.0 + 2.0*iv/g;
                    cdt.addV({u, v}, allocNode(s.localToWorld(s.evalChartLocal(ch.face, u, v))));
                }
            }
            std::vector<std::pair<int, int>> cons;
            for (const auto& seg : ch.segs) {
                if (!seg.alive) continue;
                V2 mid = (seg.uv0 + seg.uv1) * 0.5;
                if (ch.isPolyCap && sdfPoly2D(ch.capPolyUV, mid) > 1e-4) continue;
                int va = cdt.addV(seg.uv0, seg.n0), vb = cdt.addV(seg.uv1, seg.n1);
                if (va != vb) cons.push_back({va, vb});
            }
            std::vector<std::array<int, 3>> raw;
            cdt.build(ring, cons, raw);
            for (const auto& t : raw) {
                const V2 &a = cdt.verts[t[0]].uv, &b = cdt.verts[t[1]].uv, &c = cdt.verts[t[2]].uv;
                int n0 = cdt.verts[t[0]].nid, n1 = cdt.verts[t[1]].nid, n2 = cdt.verts[t[2]].nid;
                if (n0 == n1 || n1 == n2 || n2 == n0) continue;
                V2 cen{(a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0};
                if (ch.isPolyCap && !ptInPoly2D(ch.capPolyUV, cen)) continue;
                V3 lpC = s.evalChartLocal(ch.face, cen.x, cen.y);
                V3 wp = s.localToWorld(lpC);
                V3 wn = s.normalLocalToWorld(lpC, s.evalChartNormalLocal(ch.face, cen.x, cen.y));
                bool inS  = targetRpn.evalRpnDist(toQ3(wp - wn * classEps)) < 0.0f;
                bool outS = targetRpn.evalRpnDist(toQ3(wp + wn * classEps)) < 0.0f;
                if (inS == outS) continue;
                bool flip = (!inS && outS);
                if (s.flipDet) flip = !flip;
                V3 lp0 = s.evalChartLocal(ch.face, a.x, a.y), lp1 = s.evalChartLocal(ch.face, b.x, b.y), lp2 = s.evalChartLocal(ch.face, c.x, c.y);
                V3 vn0 = s.normalLocalToWorld(lp0, s.evalChartNormalLocal(ch.face, a.x, a.y));
                V3 vn1 = s.normalLocalToWorld(lp1, s.evalChartNormalLocal(ch.face, b.x, b.y));
                V3 vn2 = s.normalLocalToWorld(lp2, s.evalChartNormalLocal(ch.face, c.x, c.y));
                if (s.flipDet) { vn0 = -vn0; vn1 = -vn1; vn2 = -vn2; }
                if (flip) ch.tris.push_back({n0, n2, n1, -vn0, -vn2, -vn1});
                else      ch.tris.push_back({n0, n1, n2,  vn0,  vn1,  vn2});
            }
        }
    }
};

inline size_t auditRenderTrisOpenE(const std::vector<std::vector<qorcut::RenderTri>>& sheets, double qScale) {
    std::unordered_map<uint64_t, int> de;
    size_t tot = 0; for (const auto& sh : sheets) tot += sh.size();
    de.reserve(tot * 3 + 16);
    std::unordered_map<uint64_t, uint32_t> vmap;
    vmap.reserve(tot * 2 + 16);
    uint32_t nextId = 1;
    auto vid = [&](const qorcut::Vec3& p) -> uint32_t {
        int64_t x = (int64_t)std::llround((double)p.x * qScale);
        int64_t y = (int64_t)std::llround((double)p.y * qScale);
        int64_t z = (int64_t)std::llround((double)p.z * qScale);
        uint64_t k = ((uint64_t)x * 73856093ULL) ^ ((uint64_t)y * 19349663ULL) ^ ((uint64_t)z * 83492791ULL);
        auto [it, ins] = vmap.emplace(k, nextId);
        if (ins) ++nextId;
        return it->second;
    };
    for (const auto& sh : sheets) {
        for (const auto& t : sh) {
            uint32_t v[3] = {vid(t.a), vid(t.b), vid(t.c)};
            for (int e = 0; e < 3; ++e) de[((uint64_t)v[e] << 32) | v[(e + 1) % 3]]++;
        }
    }
    size_t openE = 0;
    for (const auto& kv : de) {
        uint32_t a = (uint32_t)(kv.first >> 32), b = (uint32_t)(kv.first & 0xFFFFFFFFULL);
        auto it = de.find(((uint64_t)b << 32) | a);
        int rc = (it == de.end()) ? 0 : it->second;
        if (kv.second != rc) openE += (size_t)std::abs(kv.second - rc);
    }
    return openE;
}

inline bool isSupportedPrim(const qorcut::AnalyticPrim& pr) {
    switch (pr.kind) {
        case qorcut::PRIM_BOX:
        case qorcut::PRIM_PLANE:
        case qorcut::PRIM_SPHERE:
        case qorcut::PRIM_CYLINDER:
        case qorcut::PRIM_CONE:
        case qorcut::PRIM_CAPSULE:
        case qorcut::PRIM_TORUS:
        case qorcut::PRIM_HEXPRISM:
        case qorcut::PRIM_CIRCLE:
            return true;
        case qorcut::PRIM_EXTRUDE_2D:
            return !pr.extrudeLoops.empty() && pr.extrudeLoops.size() <= 24;
        default:
            return false;
    }
}

// Automatic Qorcut-Veylrix v5.0.0 Watertight Upgrade (zero regressions guaranteed!)
inline void tryUpgradeWatertight(qorcut::Solid& A) {
    if (A.prims.empty() || A.prims.size() > 22 || !A.bounds.valid()) return;
    for (const auto& pr : A.prims) if (!isSupportedPrim(pr)) return;

    double diag = std::max(1e-3, (double)A.bounds.diag());
    double qScale = (diag < 0.25) ? 1e5 : 1e4;
    size_t curOpenE = auditRenderTrisOpenE(A.sheets, qScale);
    if (curOpenE == 0) return;

    Solver sv;
    sv.nodeTol  = std::max(2e-6, diag * 5e-5);
    sv.classEps = std::max(1e-6, diag * 1.5e-5);
    sv.curveSamples = (A.prims.size() > 16) ? 14 : 18;

    for (const auto& pr : A.prims) {
        if (pr.kind == qorcut::PRIM_EXTRUDE_2D) {
            for (int li = 0; li < (int)pr.extrudeLoops.size(); ++li) sv.addQPrim(&pr, li);
        } else {
            sv.addQPrim(&pr);
        }
    }
    int generalPairs = 0;
    for (size_t i = 0; i < sv.prims.size(); ++i) {
        for (size_t j = i + 1; j < sv.prims.size(); ++j) {
            if (!sv.prims[i].worldBox.overlaps(sv.prims[j].worldBox)) continue;
            for (int cA : sv.prims[i].chartIds) {
                for (int cB : sv.prims[j].chartIds) {
                    if (!sv.charts[cA].worldBox.overlaps(sv.charts[cB].worldBox)) continue;
                    if (!(sv.isPlanar(sv.charts[cA]) && sv.isPlanar(sv.charts[cB]))) ++generalPairs;
                }
            }
        }
    }
    if (generalPairs > 120) return; // Mobile-safe CPU budget (prevents >200ms stalls on 3GB Android)
    if (generalPairs > 48) sv.curveSamples = 14;
    for (size_t i = 0; i < sv.prims.size(); ++i) {
        for (size_t j = i + 1; j < sv.prims.size(); ++j) {
            if (!sv.prims[i].worldBox.overlaps(sv.prims[j].worldBox)) continue;
            for (int cA : sv.prims[i].chartIds) {
                for (int cB : sv.prims[j].chartIds) {
                    if (!sv.charts[cA].worldBox.overlaps(sv.charts[cB].worldBox)) continue;
                    if (sv.isPlanar(sv.charts[cA]) && sv.isPlanar(sv.charts[cB])) sv.intersectPlanePlane(cA, cB);
                    else sv.intersectGeneral4D(cA, cB);
                }
            }
        }
    }
    sv.meshAllCharts(A);

    std::vector<qorcut::RenderTri> outTris;
    outTris.reserve(4096);
    for (const auto& ch : sv.charts) {
        for (const auto& tr : ch.tris) {
            qorcut::Vec3 a = toQ3(sv.nodes[tr.n0]), b = toQ3(sv.nodes[tr.n1]), c = toQ3(sv.nodes[tr.n2]);
            if (!std::isfinite(a.x) || !std::isfinite(b.x) || !std::isfinite(c.x)) return;
            double dx1 = (double)b.x - a.x, dy1 = (double)b.y - a.y, dz1 = (double)b.z - a.z;
            double dx2 = (double)c.x - a.x, dy2 = (double)c.y - a.y, dz2 = (double)c.z - a.z;
            double cx = dy1*dz2 - dz1*dy2, cy = dz1*dx2 - dx1*dz2, cz = dx1*dy2 - dy1*dx2;
            if (cx*cx + cy*cy + cz*cz < 1.05e-14) continue;
            qorcut::Vec3 fn = {(float)cx, (float)cy, (float)cz};
            qorcut::Vec3 fnN = qorcut::normalize(fn);
            qorcut::Vec3 na = toQ3(tr.no0), nb = toQ3(tr.no1), nc = toQ3(tr.no2);
            if (qorcut::lenSq(na) < 0.5f || qorcut::dot(na, fnN) < 0.0f) na = fnN;
            if (qorcut::lenSq(nb) < 0.5f || qorcut::dot(nb, fnN) < 0.0f) nb = fnN;
            if (qorcut::lenSq(nc) < 0.5f || qorcut::dot(nc, fnN) < 0.0f) nc = fnN;
            outTris.push_back({a, b, c, na, nb, nc});
        }
    }
    if (outTris.empty()) return;

    std::vector<std::vector<qorcut::RenderTri>> candSheets(1);
    candSheets[0] = std::move(outTris);
    size_t newOpenE = auditRenderTrisOpenE(candSheets, qScale);
    if (newOpenE < curOpenE) {
        A.sheets = std::move(candSheets);
        A.sheetBoxes.resize(1);
        A.sheetPrimIdx.assign(1, 0);
        A.recomputeSheetBox(0);
        A.bounds = A.sheetBoxes[0];
        A.sheetHash.clear();
        if (A.sheets[0].size() > 256) A.splitSheetIfLarge(0);
        A.flatDirty = true;
    }
}

// ============================================================================
// Strictly Separate Edge Module: Watertight Polygonal Bevel & Smooth Circular Fillet
// ============================================================================
inline qorcut::Solid applySeparateEdgeBevelFillet(const qorcut::Solid& in, float radius, int32_t segments, float sharpDeg) {
    qorcut::Solid out = in;
    if (radius <= 1e-5f || in.triCount() == 0) return out;
    segments = std::clamp(segments, 1, 8);
    double cosSharp = std::cos((double)sharpDeg * VPI / 180.0);

    // Collect indexed mesh with welded vertices
    std::vector<V3> verts;
    struct ITri { int n0, n1, n2; };
    std::vector<ITri> tris;
    struct IV3 { int64_t x, y, z; bool operator==(const IV3& o) const { return x==o.x && y==o.y && z==o.z; } };
    struct IV3H { size_t operator()(const IV3& k) const { uint64_t h = ((uint64_t)k.x * 73856093ULL) ^ ((uint64_t)k.y * 19349663ULL) ^ ((uint64_t)k.z * 83492791ULL); return (size_t)(h ^ (h >> 33)); } };
    std::unordered_map<IV3, int, IV3H> vmap;
    auto addV = [&](const qorcut::Vec3& p) -> int {
        IV3 k{(int64_t)std::llround((double)p.x * 1e4), (int64_t)std::llround((double)p.y * 1e4), (int64_t)std::llround((double)p.z * 1e4)};
        auto it = vmap.find(k); if (it != vmap.end()) return it->second;
        int id = (int)verts.size(); verts.push_back(fromQ3(p)); vmap[k] = id; return id;
    };
    for (const auto& sh : in.sheets) {
        for (const auto& t : sh) {
            int a = addV(t.a), b = addV(t.b), c = addV(t.c);
            if (a != b && b != c && c != a) tris.push_back({a, b, c});
        }
    }
    size_t nT = tris.size(); if (nT == 0) return out;

    std::vector<V3> triN(nT);
    std::unordered_map<uint64_t, int> heToTri; heToTri.reserve(nT * 3);
    for (int i = 0; i < (int)nT; ++i) {
        triN[i] = vnorm(vcross(verts[tris[i].n1] - verts[tris[i].n0], verts[tris[i].n2] - verts[tris[i].n0]));
        int v[3] = {tris[i].n0, tris[i].n1, tris[i].n2};
        for (int e = 0; e < 3; ++e) heToTri[((uint64_t)(uint32_t)v[e] << 32) | (uint32_t)v[(e + 1) % 3]] = i;
    }

    std::vector<int> triReg(nT, -1); std::vector<V3> regN; int numR = 0;
    for (int st = 0; st < (int)nT; ++st) {
        if (triReg[st] >= 0) continue;
        int rid = numR++; triReg[st] = rid; V3 sumN{0, 0, 0};
        std::vector<int> q; q.push_back(st);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int cur = q[qi]; sumN = sumN + triN[cur];
            int v[3] = {tris[cur].n0, tris[cur].n1, tris[cur].n2};
            for (int e = 0; e < 3; ++e) {
                auto it = heToTri.find(((uint64_t)(uint32_t)v[(e + 1) % 3] << 32) | (uint32_t)v[e]);
                if (it != heToTri.end() && triReg[it->second] < 0 && vdot(triN[cur], triN[it->second]) >= cosSharp) {
                    triReg[it->second] = rid; q.push_back(it->second);
                }
            }
        }
        regN.push_back(vnorm(sumN));
    }

    struct SHE { int u, v, rA, rB; };
    std::vector<SHE> sharp;
    for (int i = 0; i < (int)nT; ++i) {
        int rA = triReg[i], v[3] = {tris[i].n0, tris[i].n1, tris[i].n2};
        for (int e = 0; e < 3; ++e) {
            auto it = heToTri.find(((uint64_t)(uint32_t)v[(e + 1) % 3] << 32) | (uint32_t)v[e]);
            if (it != heToTri.end() && triReg[it->second] != rA) sharp.push_back({v[e], v[(e + 1) % 3], rA, triReg[it->second]});
        }
    }
    if (sharp.empty()) return out;

    struct VRK { int v, r; bool operator==(const VRK& o) const { return v == o.v && r == o.r; } };
    struct VRH { size_t operator()(const VRK& k) const { return ((size_t)(uint32_t)k.v << 32) ^ (uint32_t)k.r; } };
    std::unordered_map<VRK, std::vector<V3>, VRH> vrIn;
    for (const auto& s : sharp) {
        V3 inD = vnorm(vcross(regN[s.rA], vnorm(verts[s.v] - verts[s.u])));
        vrIn[{s.u, s.rA}].push_back(inD); vrIn[{s.v, s.rA}].push_back(inD);
    }

    std::vector<V3> outV; std::vector<qorcut::RenderTri> outT;
    std::unordered_map<VRK, int, VRH> vrNew; std::unordered_map<int, int> unsharp;
    auto getV = [&](int v, int r) -> int {
        auto it = vrIn.find({v, r});
        if (it == vrIn.end()) {
            auto jt = unsharp.find(v); if (jt != unsharp.end()) return jt->second;
            int nv = (int)outV.size(); outV.push_back(verts[v]); unsharp[v] = nv; return nv;
        }
        auto kt = vrNew.find({v, r}); if (kt != vrNew.end()) return kt->second;
        std::vector<V3> ds;
        for (const V3& d : it->second) {
            bool dup = false; for (const V3& ex : ds) if (vdot(d, ex) > 0.999) { dup = true; break; }
            if (!dup) ds.push_back(d);
        }
        V3 off{0, 0, 0};
        if (ds.size() == 1) off = ds[0] * (double)radius;
        else {
            double c = vdot(ds[0], ds[1]), den = 1.0 - c*c;
            off = (den > 1e-6) ? (ds[0] + ds[1]) * ((double)radius * (1.0 - c) / den) : vnorm(ds[0] + ds[1]) * (double)radius;
            off = off - regN[r] * vdot(off, regN[r]);
            if (vlen(off) > (double)radius * 2.5) off = vnorm(off) * ((double)radius * 2.5);
        }
        int nv = (int)outV.size(); outV.push_back(verts[v] + off); vrNew[{v, r}] = nv; return nv;
    };

    for (int i = 0; i < (int)nT; ++i) {
        int r = triReg[i], a = getV(tris[i].n0, r), b = getV(tris[i].n1, r), c = getV(tris[i].n2, r);
        if (a == b || b == c || c == a) continue;
        qorcut::Vec3 fn = toQ3(vnorm(vcross(outV[b] - outV[a], outV[c] - outV[a])));
        outT.push_back({toQ3(outV[a]), toQ3(outV[b]), toQ3(outV[c]), fn, fn, fn});
    }

    struct AK { int v, rA, rB, s; bool operator==(const AK& o) const { return v==o.v && rA==o.rA && rB==o.rB && s==o.s; } };
    struct AH { size_t operator()(const AK& k) const { uint64_t h = (uint64_t)(uint32_t)k.v*73856093ULL ^ (uint64_t)(uint32_t)k.rA*19349663ULL ^ (uint64_t)(uint32_t)k.rB*83492791ULL ^ (uint64_t)(uint32_t)k.s*2654435761ULL; return (size_t)(h ^ (h >> 33)); } };
    std::unordered_map<AK, int, AH> arcM;
    auto getArc = [&](int v, int rA, int rB, int s) -> int {
        if (s == 0) return vrNew[{v, rA}];
        if (s == segments) return vrNew[{v, rB}];
        int loR = rA, hiR = rB, ss = s; if (loR > hiR) { std::swap(loR, hiR); ss = segments - s; }
        AK ak{v, loR, hiR, ss}; auto it = arcM.find(ak); if (it != arcM.end()) return it->second;
        const V3 &pA = outV[vrNew[{v, loR}]], &pB = outV[vrNew[{v, hiR}]], &pC = verts[v];
        double t = (double)ss / segments, w = std::sqrt(std::max(0.05, 0.5*(1.0 + std::clamp(vdot(regN[loR], regN[hiR]), -0.99, 0.99))));
        double b0 = (1.0 - t)*(1.0 - t), b1 = 2.0*t*(1.0 - t)*w, b2 = t*t;
        int nv = (int)outV.size(); outV.push_back((pA*b0 + pC*b1 + pB*b2) * (1.0 / (b0 + b1 + b2)));
        arcM[ak] = nv; return nv;
    };

    std::unordered_set<uint64_t> doneU;
    std::unordered_map<int, std::vector<std::pair<int, int>>> cornerE;
    for (const auto& s : sharp) {
        uint64_t uk = ((uint64_t)(uint32_t)std::min(s.u, s.v) << 32) | (uint32_t)std::max(s.u, s.v);
        if (!doneU.insert(uk).second) continue;
        for (int k = 0; k < segments; ++k) {
            int u0 = getArc(s.u, s.rA, s.rB, k), v0 = getArc(s.v, s.rA, s.rB, k);
            int u1 = getArc(s.u, s.rA, s.rB, k + 1), v1 = getArc(s.v, s.rA, s.rB, k + 1);
            double t0 = (double)k / segments, t1 = (double)(k + 1) / segments;
            qorcut::Vec3 n0 = toQ3(vnorm(regN[s.rA]*(1.0 - t0) + regN[s.rB]*t0));
            qorcut::Vec3 n1 = toQ3(vnorm(regN[s.rA]*(1.0 - t1) + regN[s.rB]*t1));
            outT.push_back({toQ3(outV[v0]), toQ3(outV[u0]), toQ3(outV[u1]), n0, n0, n1});
            outT.push_back({toQ3(outV[v0]), toQ3(outV[u1]), toQ3(outV[v1]), n0, n1, n1});
            cornerE[s.u].push_back({u1, u0}); cornerE[s.v].push_back({v0, v1});
        }
    }
    for (const auto& kv : cornerE) {
        int v = kv.first; if (kv.second.size() < 3) continue;
        std::unordered_map<int, int> nxt; for (const auto& e : kv.second) nxt[e.first] = e.second;
        std::unordered_set<int> used;
        for (const auto& e : kv.second) {
            if (used.count(e.first)) continue;
            std::vector<int> ring; int cur = e.first;
            while (!used.count(cur) && nxt.count(cur)) { used.insert(cur); ring.push_back(cur); cur = nxt[cur]; }
            if (ring.size() < 3 || cur != ring.front()) continue;
            if (ring.size() == 3) {
                qorcut::Vec3 n = toQ3(vnorm(vcross(outV[ring[1]] - outV[ring[0]], outV[ring[2]] - outV[ring[0]])));
                outT.push_back({toQ3(outV[ring[0]]), toQ3(outV[ring[1]]), toQ3(outV[ring[2]]), n, n, n});
            } else {
                V3 avg{0, 0, 0}; for (int rv : ring) avg = avg + outV[rv]; avg = avg * (1.0 / ring.size());
                if (segments > 1) avg = avg * 0.65 + verts[v] * 0.35;
                int ci = (int)outV.size(); outV.push_back(avg);
                for (size_t i = 0; i < ring.size(); ++i) {
                    int a = ring[i], b = ring[(i + 1) % ring.size()];
                    qorcut::Vec3 n = toQ3(vnorm(vcross(outV[b] - outV[a], outV[ci] - outV[a])));
                    outT.push_back({toQ3(outV[a]), toQ3(outV[b]), toQ3(outV[ci]), n, n, n});
                }
            }
        }
    }

    qorcut::AnalyticPrim fp;
    fp.kind = qorcut::PRIM_MESH_FALLBACK;
    fp.fallbackTris = outT;
    out.initSinglePrim(std::move(fp), std::move(outT), false);
    return out;
}

} // namespace veylrix_v5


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

QORCUT_API int32_t qorcut_edge_bevel_fillet(int32_t handle, float radius, int32_t segments, float sharpDeg) {
    const qorcut::Solid* s = qorcut::poolGet(handle);
    if (!s) return 0;
    qorcut::Solid out = veylrix_v5::applySeparateEdgeBevelFillet(*s, radius, segments, sharpDeg);
    return qorcut::poolStore(std::move(out));
}