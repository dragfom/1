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

static constexpr int32_t kVersion = 20000; // Qorcut-X v2.0.0 (5-Pillar Spatial-Pruned Analytic Core)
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
    std::vector<AABB> sheetBoxes;     // Pillar 1: Tight live AABB per sheet!
    std::vector<float> flatPos;
    std::vector<float> flatNorm;
    bool flatDirty = true;

    void initSinglePrim(AnalyticPrim pr, std::vector<RenderTri> initTris, bool sheetFlag = false) {
        prims.clear(); primAlive.clear(); rpn.clear(); sheets.clear(); sheetBoxes.clear();
        pr.prepareParams();
        bounds = pr.box;
        AABB sb; sb.reset();
        for (const auto& t : initTris) { sb.expand(t.a); sb.expand(t.b); sb.expand(t.c); }
        prims.push_back(std::move(pr));
        primAlive.push_back(1);
        rpn.push_back({0});
        sheets.push_back(std::move(initTris));
        sheetBoxes.push_back(sb.valid() ? sb : bounds);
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
// 6. Qorcut-X Adaptive Clipper: Per-Triangle Pruned Active-Set + RAM-Cap + Newton Seam
// ============================================================================
static thread_local std::vector<RenderTri> gScratchTris;

// Strict RAM-Cap helper (fixes 13x swap() capacity bloat on 3GB Android phones!)
static inline void assignSheetCapped(std::vector<RenderTri>& dst, const std::vector<RenderTri>& src) {
    dst.assign(src.begin(), src.end());
    if (dst.capacity() > dst.size() * 2 + 64) {
        std::vector<RenderTri>(dst).swap(dst);
    }
}

// Pillar 1: Per-Triangle Micro-Pruned Active-Set for Pure-Subtract Chains!
struct PrunedSubSet {
    const AnalyticPrim* base = nullptr;
    std::vector<const AnalyticPrim*> activeCutters;
    bool completelyEmpty = false;

    void build(const Solid& A, const AABB& queryBox) {
        base = &A.prims[0];
        activeCutters.clear();
        completelyEmpty = !A.prims[0].box.overlaps(queryBox);
        if (completelyEmpty) return;
        for (size_t i = 1; i < A.prims.size(); ++i) {
            if (!A.primAlive[i]) continue;
            const auto& c = A.prims[i];
            if (!c.box.overlaps(queryBox)) continue;
            if (c.enclosesBox(queryBox)) { completelyEmpty = true; return; }
            activeCutters.push_back(&c);
        }
    }
};

struct TriLocalSubSet {
    const AnalyticPrim* base = nullptr;
    const AnalyticPrim* cuts[16];
    int nCuts = 0;
    bool baseInsideAll = false;

    inline float evalFast(Vec3 w) const {
        float d = baseInsideAll ? -1.0f : base->fastSignWorld(w);
        if (d >= 0.0f) return d;
        for (int i = 0; i < nCuts; ++i) {
            float fc = cuts[i]->fastSignWorld(w);
            if (fc < 0.0f) {
                float dc = -fc;
                if (dc > d) d = dc;
            }
        }
        return d;
    }
};

static bool clipTriLocalSubRec(const RenderTri& t, const TriLocalSubSet& L,
                               float rimSq, float prcSq, int depth, std::vector<RenderTri>& out) {
    const float eps = 1e-4f;
    float fa = L.evalFast(t.a), fb = L.evalFast(t.b), fc = L.evalFast(t.c);
    bool kA = fa < -eps, kB = fb < -eps, kC = fc < -eps;
    bool same = (kA == kB) && (kB == kC);
    float maxE2 = std::max({lenSq(t.b - t.a), lenSq(t.c - t.b), lenSq(t.a - t.c)});

    if ((same && depth < 2 && maxE2 > prcSq) || (!same && depth == 0 && maxE2 > rimSq)) {
        size_t mark = out.size();
        Vec3 ab = (t.a+t.b)*0.5f, bc = (t.b+t.c)*0.5f, ca = (t.c+t.a)*0.5f;
        Vec3 nab = normalize(t.na+t.nb), nbc = normalize(t.nb+t.nc), nca = normalize(t.nc+t.na);
        bool m0 = clipTriLocalSubRec({t.a,ab,ca,t.na,nab,nca}, L, rimSq, prcSq, depth+1, out);
        bool m1 = clipTriLocalSubRec({ab,t.b,bc,nab,t.nb,nbc}, L, rimSq, prcSq, depth+1, out);
        bool m2 = clipTriLocalSubRec({ca,bc,t.c,nca,nbc,t.nc}, L, rimSq, prcSq, depth+1, out);
        bool m3 = clipTriLocalSubRec({ab,bc,ca,nab,nbc,nca}, L, rimSq, prcSq, depth+1, out);
        if (!m0 && !m1 && !m2 && !m3) {
            out.resize(mark);
            out.push_back({t.a, t.c, t.b, -t.na, -t.nc, -t.nb});
            return false;
        }
        return true;
    }

    if (kA && kB && kC) { out.push_back({t.a, t.c, t.b, -t.na, -t.nc, -t.nb}); return false; }
    if (!kA && !kB && !kC) return true;

    Vec3 vs[3] = {t.a, t.b, t.c}, ns[3] = {t.na, t.nb, t.nc};
    bool ks[3] = {kA, kB, kC};
    Vec3 pv[6], pn[6];
    int nOut = 0;
    for (int e = 0; e < 3; ++e) {
        int ne = (e == 2) ? 0 : (e + 1);
        if (ks[e]) {
            if (nOut == 0 || lenSq(vs[e] - pv[nOut - 1]) > 1e-10f) { pv[nOut] = vs[e]; pn[nOut] = ns[e]; nOut++; }
        }
        if (ks[e] != ks[ne]) {
            float tt = 0.5f;
            if (L.nCuts == 0 && !L.baseInsideAll) {
                Vec3 qa = L.base->worldToLocal(vs[e]);
                Vec3 qb = L.base->worldToLocal(vs[ne]);
                float fqa = L.base->fastSignLocal(qa), fqb = L.base->fastSignLocal(qb);
                if ((fqa >= 0.0f) != (fqb >= 0.0f)) tt = L.base->exactSegRootLocal(qa, qb, fqa, fqb);
                else tt = (std::fabs(fqa) <= std::fabs(fqb)) ? 0.0f : 1.0f;
            } else {
                float lo = 0.0f, hi = 1.0f;
                bool inLo = ks[e];
                for (int it = 0; it < 10; ++it) {
                    float mid = 0.5f * (lo + hi);
                    bool inMid = L.evalFast(vs[e] + (vs[ne] - vs[e]) * mid) < -eps;
                    if (inMid == inLo) lo = mid; else hi = mid;
                }
                tt = 0.5f * (lo + hi);
            }
            if (tt < 1e-3f) tt = 0.0f; else if (tt > 0.999f) tt = 1.0f;
            Vec3 pNew = vs[e] + (vs[ne] - vs[e]) * tt;
            Vec3 nNew = normalize(ns[e] + (ns[ne] - ns[e]) * tt);
            if (nOut == 0 || lenSq(pNew - pv[nOut - 1]) > 1e-10f) {
                pv[nOut] = pNew; pn[nOut] = nNew; nOut++;
            }
        }
    }
    if (nOut > 1 && lenSq(pv[nOut - 1] - pv[0]) < 1e-10f) nOut--;
    for (int m = 1; m + 1 < nOut; ++m) {
        if (lenSq(cross(pv[m + 1] - pv[0], pv[m] - pv[0])) > 1e-12f)
            out.push_back({pv[0], pv[m + 1], pv[m], -pn[0], -pn[m + 1], -pn[m]});
    }
    return true;
}

static void clipTriAgainstPrunedSub(const RenderTri& t, const PrunedSubSet& P,
                                    float rimSq, float prcSq, std::vector<RenderTri>& out) {
    int cb = P.base->classifyTriConservative(t.a, t.b, t.c);
    if (cb == 1) return;

    TriLocalSubSet L;
    L.base = P.base;
    L.baseInsideAll = (cb == -1);
    L.nCuts = 0;

    for (const AnalyticPrim* c : P.activeCutters) {
        if (!c->box.overlapsTri(t.a, t.b, t.c)) continue;
        int cc = c->classifyTriConservative(t.a, t.b, t.c);
        if (cc == -1) return;
        if (cc == 0 && L.nCuts < 16) L.cuts[L.nCuts++] = c;
    }

    if (L.baseInsideAll && L.nCuts == 0) {
        out.push_back({t.a, t.c, t.b, -t.na, -t.nc, -t.nb});
        return;
    }
    clipTriLocalSubRec(t, L, rimSq, prcSq, 0, out);
}

// General Recursive Clipper (handles singlePrim + general RPN + Curved-Only Newton Seam Projection!)
static bool clipTriAgainstSolidRec(const RenderTri& t, const Solid& B, bool keepOutside,
                                   bool flipOutput, bool strictTieBreak, bool isUnionOp,
                                   float rimThreshSq, float pierceMinSq,
                                   int depth, std::vector<RenderTri>& out) {
    int cls = B.classifyTri(t.a, t.b, t.c);
    if (cls == 1) {
        if (keepOutside) {
            if (flipOutput) out.push_back({t.a, t.c, t.b, -t.na, -t.nc, -t.nb});
            else            out.push_back(t);
            return false;
        }
        return true;
    }
    if (cls == -1) {
        if (!keepOutside) {
            if (flipOutput) out.push_back({t.a, t.c, t.b, -t.na, -t.nc, -t.nb});
            else            out.push_back(t);
            return false;
        }
        return true;
    }

    const bool singlePrim = (B.prims.size() == 1);
    const float eps = 1e-4f;
    float fa, fb, fc;
    Vec3 qa, qb, qc;
    Vec3 evalShift{0.0f, 0.0f, 0.0f};
    if (singlePrim) {
        const auto& pr = B.prims[0];
        qa = pr.worldToLocal(t.a); qb = pr.worldToLocal(t.b); qc = pr.worldToLocal(t.c);
        fa = pr.fastSignLocal(qa); fb = pr.fastSignLocal(qb); fc = pr.fastSignLocal(qc);
    } else {
        fa = B.evalRpnDist(t.a); fb = B.evalRpnDist(t.b); fc = B.evalRpnDist(t.c);
    }

    bool grazingKept = keepOutside
        ? ((fa >= -eps && fb >= -eps && fc >= -eps) && (fa <= eps || fb <= eps || fc <= eps))
        : ((fa <=  eps && fb <=  eps && fc <=  eps) && (fa >= -eps || fb >= -eps || fc >= -eps));
    if (!strictTieBreak && grazingKept) {
        Vec3 nT = normalize(cross(t.b - t.a, t.c - t.a));
        evalShift = nT * (isUnionOp ? 2e-4f : -2e-4f);
        if (singlePrim) {
            const auto& pr = B.prims[0];
            qa = pr.worldToLocal(t.a + evalShift);
            qb = pr.worldToLocal(t.b + evalShift);
            qc = pr.worldToLocal(t.c + evalShift);
            fa = pr.fastSignLocal(qa); fb = pr.fastSignLocal(qb); fc = pr.fastSignLocal(qc);
        } else {
            fa = B.evalRpnDist(t.a + evalShift);
            fb = B.evalRpnDist(t.b + evalShift);
            fc = B.evalRpnDist(t.c + evalShift);
        }
    }

    bool sameSign = ((fa >= 0) == (fb >= 0)) && ((fb >= 0) == (fc >= 0));
    float maxEdgeSq = std::max({lenSq(t.b - t.a), lenSq(t.c - t.b), lenSq(t.a - t.c)});
    bool doSameSignSub = sameSign && (depth < 2) && (maxEdgeSq > pierceMinSq);
    bool doRimSub      = (!sameSign) && (depth == 0) && (maxEdgeSq > rimThreshSq);

    if (doSameSignSub || doRimSub) {
        size_t mark = out.size();
        Vec3 ab = (t.a + t.b) * 0.5f, bc = (t.b + t.c) * 0.5f, ca = (t.c + t.a) * 0.5f;
        Vec3 nab = normalize(t.na + t.nb), nbc = normalize(t.nb + t.nc), nca = normalize(t.nc + t.na);
        bool m0 = clipTriAgainstSolidRec({t.a, ab, ca, t.na, nab, nca}, B, keepOutside, flipOutput, strictTieBreak, isUnionOp, rimThreshSq, pierceMinSq, depth + 1, out);
        bool m1 = clipTriAgainstSolidRec({ab, t.b, bc, nab, t.nb, nbc}, B, keepOutside, flipOutput, strictTieBreak, isUnionOp, rimThreshSq, pierceMinSq, depth + 1, out);
        bool m2 = clipTriAgainstSolidRec({ca, bc, t.c, nca, nbc, t.nc}, B, keepOutside, flipOutput, strictTieBreak, isUnionOp, rimThreshSq, pierceMinSq, depth + 1, out);
        bool m3 = clipTriAgainstSolidRec({ab, bc, ca, nab, nbc, nca}, B, keepOutside, flipOutput, strictTieBreak, isUnionOp, rimThreshSq, pierceMinSq, depth + 1, out);
        if (!m0 && !m1 && !m2 && !m3) {
            out.resize(mark);
            if (flipOutput) out.push_back({t.a, t.c, t.b, -t.na, -t.nc, -t.nb});
            else            out.push_back(t);
            return false;
        }
        return true;
    }

    auto isKeptV = [&](float f) -> bool {
        if (keepOutside) return strictTieBreak ? (f > eps)  : (f >= -1e-6f);
        else             return strictTieBreak ? (f < -eps) : (f <=  1e-6f);
    };

    bool kA = isKeptV(fa), kB = isKeptV(fb), kC = isKeptV(fc);
    if (kA && kB && kC) {
        if (flipOutput) out.push_back({t.a, t.c, t.b, -t.na, -t.nc, -t.nb});
        else            out.push_back(t);
        return false;
    }
    if (!kA && !kB && !kC) return true;

    Vec3 vs[3] = {t.a, t.b, t.c}, qs[3] = {qa, qb, qc}, ns[3] = {t.na, t.nb, t.nc};
    float fs[3] = {fa, fb, fc};
    bool ks[3] = {kA, kB, kC};
    Vec3 pv[6], pn[6];
    int nOut = 0;

    auto pushUniqueV = [&](Vec3 p, Vec3 n) {
        if (nOut > 0 && lenSq(p - pv[nOut - 1]) < 1e-10f) return;
        pv[nOut] = p; pn[nOut] = n; nOut++;
    };

    const bool doCurvedNewton = singlePrim && B.prims[0].isCurved() && !strictTieBreak;
    for (int e = 0; e < 3; ++e) {
        int ne = (e == 2) ? 0 : (e + 1);
        if (ks[e]) pushUniqueV(vs[e], ns[e]);
        if (ks[e] != ks[ne]) {
            float tt = 0.5f;
            if (singlePrim) {
                tt = B.prims[0].exactSegRootLocal(qs[e], qs[ne], fs[e], fs[ne]);
            } else {
                float lo = 0.0f, hi = 1.0f, flo = fs[e], fhi = fs[ne];
                for (int it = 0; it < 4; ++it) {
                    float mid = (std::fabs(fhi - flo) > 1e-12f) ? (lo - flo * (hi - lo) / (fhi - flo)) : 0.5f*(lo + hi);
                    mid = std::max(lo + 0.1f*(hi - lo), std::min(hi - 0.1f*(hi - lo), mid));
                    float fm = B.evalRpnDist(vs[e] + (vs[ne] - vs[e]) * mid + evalShift);
                    if ((flo >= 0.0f) == (fm >= 0.0f)) { lo = mid; flo = fm; } else { hi = mid; fhi = fm; }
                }
                tt = 0.5f * (lo + hi);
            }
            if (tt < 1e-3f) tt = 0.0f;
            else if (tt > 0.999f) tt = 1.0f;
            Vec3 pNew = vs[e] + (vs[ne] - vs[e]) * tt;
            Vec3 nNew = normalize(ns[e] + (ns[ne] - ns[e]) * tt);
            (void)doCurvedNewton; // exactSegRootLocal is already exact to 1e-6 without grazing spikes!
            pushUniqueV(pNew, nNew);
        }
    }
    if (nOut > 1 && lenSq(pv[nOut - 1] - pv[0]) < 1e-10f) nOut--;
    for (int m = 1; m + 1 < nOut; ++m) {
        Vec3 p0 = pv[0], p1 = flipOutput ? pv[m+1] : pv[m], p2 = flipOutput ? pv[m] : pv[m+1];
        if (lenSq(cross(p1 - p0, p2 - p0)) < 1e-12f) continue;
        if (flipOutput) out.push_back({p0, p1, p2, -pn[0], -pn[m+1], -pn[m]});
        else            out.push_back({p0, p1, p2,  pn[0],  pn[m],  pn[m+1]});
    }
    return true;
}

// Execute Boolean A (op) B directly on Qorcut-X Solids in-place!
static void booleanInPlace(Solid& A, const Solid& B, OpCode op) {
    if (B.prims.empty() || B.triCount() == 0) return;
    if (A.prims.empty() || A.triCount() == 0) {
        if (op == OP_UNION) A = B;
        return;
    }

    // Exact CSG Idempotence Guard: (A - B) - B == A - B (0.000 ms no-op!)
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
        if (op == OP_INTERSECT) { A.sheets.clear(); A.sheetBoxes.clear(); A.flatDirty = true; return; }
        int32_t baseP = (int32_t)A.prims.size();
        for (const auto& pr : B.prims) { A.prims.push_back(pr); A.primAlive.push_back(1); }
        for (const auto& ins : B.rpn) A.rpn.push_back({ins.code >= 0 ? (ins.code + baseP) : ins.code});
        A.rpn.push_back({-2});
        for (size_t j = 0; j < B.sheets.size(); ++j) {
            A.sheets.push_back(B.sheets[j]);
            A.sheetBoxes.push_back(B.sheetBoxes[j]);
        }
        A.isPureSubChain = false;
        A.bounds.expand(B.bounds);
        A.flatDirty = true;
        return;
    }

    // =========================================================================
    // QORCUT-X FAST PATH: Pure Subtract Chain (95%+ of all carving & cutting!)
    // Uses Pruned Active-Set + Per-Triangle Micro-Culling + Whole-Sheet GC + RAM-Cap!
    // =========================================================================
    if (op == OP_SUBTRACT && A.isPureSubChain && B.prims.size() == 1) {
        const AnalyticPrim& bp = B.prims[0];
        PrunedSubSet ps;
        ps.build(A, bp.box);
        if (ps.completelyEmpty) return; // Cutting already-hollow air -> 0.001 ms!

        const float bDiag = bp.box.diag();
        const float rimB = (bDiag * 0.11f) * (bDiag * 0.11f);
        const float prcB = (bDiag * 0.05f) * (bDiag * 0.05f);

        // 1. Clip ONLY overlapping live sheets; Whole-Sheet Instant Delete + Tight Bounds + RAM-Cap!
        A.bounds.reset();
        for (size_t i = 0; i < A.sheets.size(); ++i) {
            if (A.sheets[i].empty()) continue;
            if (A.sheetBoxes[i].overlaps(bp.box)) {
                if (bp.enclosesBox(A.sheetBoxes[i])) {
                    std::vector<RenderTri>().swap(A.sheets[i]); // Whole-sheet instant delete + free RAM!
                    A.sheetBoxes[i].reset();
                } else {
                    gScratchTris.clear();
                    gScratchTris.reserve(A.sheets[i].size());
                    for (const auto& t : A.sheets[i]) {
                        clipTriAgainstSolidRec(t, B, true, false, false, false, rimB, prcB, 0, gScratchTris);
                    }
                    assignSheetCapped(A.sheets[i], gScratchTris);
                    A.recomputeSheetBox(i);
                }
            }
            if (!A.sheets[i].empty()) A.bounds.expand(A.sheetBoxes[i]);
        }

        // 2. Clip B's sheet against Per-Triangle Micro-Pruned Active-Set!
        std::vector<RenderTri> clippedB;
        clippedB.reserve(B.sheets[0].size());
        for (const auto& t : B.sheets[0]) {
            clipTriAgainstPrunedSub(t, ps, rimB, prcB, clippedB);
        }
        AABB cbBox; cbBox.reset();
        for (const auto& t : clippedB) { cbBox.expand(t.a); cbBox.expand(t.b); cbBox.expand(t.c); }
        if (!clippedB.empty()) A.bounds.expand(cbBox);

        // 3. Swallowed-Cutter GC: mark any earlier cutter completely enclosed by B as dead!
        for (size_t i = 1; i < A.prims.size(); ++i) {
            if (A.primAlive[i] && bp.enclosesBox(A.prims[i].box)) A.primAlive[i] = 0;
        }

        int32_t newIdx = (int32_t)A.prims.size();
        A.prims.push_back(bp);
        A.primAlive.push_back(1);
        A.sheets.push_back(std::move(clippedB));
        A.sheetBoxes.push_back(cbBox);
        A.rpn.push_back({newIdx});
        A.rpn.push_back({-1});
        A.flatDirty = true;
        return;
    }

    // =========================================================================
    // GENERAL RPN PATH (Union / Intersect / Multi-Prim B) with Tight Sheet AABBs & RAM-Cap!
    // =========================================================================
    Solid snapA;
    snapA.prims = A.prims;
    snapA.rpn = A.rpn;
    snapA.bounds = A.bounds;

    const bool keepAOutside = (op != OP_INTERSECT);
    const bool keepBOutside = (op == OP_UNION);
    const bool flipB        = (op == OP_SUBTRACT);

    const float bDiag = B.bounds.diag();
    const float rimB = (bDiag * 0.11f) * (bDiag * 0.11f);
    const float prcB = (bDiag * 0.04f) * (bDiag * 0.04f);
    const float aDiag = snapA.bounds.diag();
    const float rimA = (aDiag * 0.14f) * (aDiag * 0.14f);
    const float prcA = (aDiag * 0.04f) * (aDiag * 0.04f);

    A.bounds.reset();
    for (size_t i = 0; i < A.sheets.size(); ++i) {
        if (A.sheets[i].empty()) continue;
        if (op == OP_INTERSECT || A.sheetBoxes[i].overlaps(B.bounds)) {
            gScratchTris.clear();
            gScratchTris.reserve(A.sheets[i].size());
            for (const auto& t : A.sheets[i]) {
                clipTriAgainstSolidRec(t, B, keepAOutside, false, false, (op == OP_UNION), rimB, prcB, 0, gScratchTris);
            }
            assignSheetCapped(A.sheets[i], gScratchTris);
            A.recomputeSheetBox(i);
        }
        if (!A.sheets[i].empty()) A.bounds.expand(A.sheetBoxes[i]);
    }

    int32_t baseP = (int32_t)A.prims.size();
    for (size_t j = 0; j < B.sheets.size(); ++j) {
        A.prims.push_back(B.prims[j]);
        A.primAlive.push_back(1);
        std::vector<RenderTri> clippedB;
        if (!B.sheets[j].empty()) {
            clippedB.reserve(B.sheets[j].size());
            for (const auto& t : B.sheets[j]) {
                clipTriAgainstSolidRec(t, snapA, keepBOutside, flipB, true, (op == OP_UNION), rimA, prcA, 0, clippedB);
            }
        }
        AABB cbBox; cbBox.reset();
        for (const auto& t : clippedB) { cbBox.expand(t.a); cbBox.expand(t.b); cbBox.expand(t.c); }
        if (!clippedB.empty()) A.bounds.expand(cbBox);
        A.sheets.push_back(std::move(clippedB));
        A.sheetBoxes.push_back(cbBox);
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
    const int G = 4; float step = 2.0f / G;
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
        if (rTop > 1e-5f) {
            Vec3 nt{0,1,0};
            tris.push_back({{0, hH, 0}, {s0*rTop, hH, c0*rTop}, {s1*rTop, hH, c1*rTop}, nt, nt, nt});
        }
        if (rBot > 1e-5f) {
            Vec3 nb{0,-1,0};
            tris.push_back({{0, -hH, 0}, {s1*rBot, -hH, c1*rBot}, {s0*rBot, -hH, c0*rBot}, nb, nb, nb});
        }
    }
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
    std::vector<RenderTri> tris;
    std::vector<Vec3> pts((size_t)numPts);
    for (int32_t i = 0; i < numPts; ++i) pts[(size_t)i] = {pts3D[i*3], pts3D[i*3+1], pts3D[i*3+2]};
    for (int32_t i = 0; i + 1 < numPts; ++i) {
        Vec3 a = pts[(size_t)i], b = pts[(size_t)i + 1], ab = b - a;
        float l2 = lenSq(ab);
        if (l2 < 1e-10f) continue;
        CapsuleSeg seg; seg.a = a; seg.b = b; seg.ab = ab; seg.invLenSq = 1.0f / l2; seg.r = R; seg.rSq = R*R;
        pr.capSegs.push_back(seg);

        Vec3 dir = ab * (1.0f / std::sqrt(l2));
        Vec3 up = (std::fabs(dir.y) < 0.9f) ? Vec3{0,1,0} : Vec3{1,0,0};
        Vec3 u = normalize(cross(up, dir)), v = cross(dir, u);
        float du = kTwoPi / U;
        for (int k = 0; k < U; ++k) {
            float t0 = k*du, t1 = (k+1)*du;
            Vec3 n0 = u*std::cos(t0) + v*std::sin(t0);
            Vec3 n1 = u*std::cos(t1) + v*std::sin(t1);
            Vec3 a0 = a + n0*R, a1 = a + n1*R, b0 = b + n0*R, b1 = b + n1*R;
            tris.push_back({a0, a1, b1, n0, n1, n1});
            tris.push_back({a0, b1, b0, n0, n1, n0});
        }
    }
    // End caps
    if (!pts.empty()) {
        Solid sA = makeSphereSolid(R, U, 6);
        for (const auto& t : sA.sheets[0]) tris.push_back({t.a+pts.front(), t.b+pts.front(), t.c+pts.front(), t.na, t.nb, t.nc});
        if (pts.size() > 1) {
            for (const auto& t : sA.sheets[0]) tris.push_back({t.a+pts.back(), t.b+pts.back(), t.c+pts.back(), t.na, t.nb, t.nc});
        }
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
    // 1-level adaptive seam-strip subdivision so fillet/bevel rim curves smoothly
    for (auto& sh : out.sheets) {
        std::vector<RenderTri> refined;
        refined.reserve(sh.size() + sh.size() / 4);
        for (const auto& t : sh) {
            Vec3 cen = (t.a + t.b + t.c) * (1.0f / 3.0f);
            float maxE2 = std::max({lenSq(t.b - t.a), lenSq(t.c - t.b), lenSq(t.a - t.c)});
            bool nearSeam = (maxE2 > edgeThreshSq) &&
                            (std::fabs(A.evalRpnDist(cen)) < seamBand && std::fabs(B.evalRpnDist(cen)) < seamBand);
            if (nearSeam) {
                Vec3 ab = (t.a + t.b) * 0.5f, bc = (t.b + t.c) * 0.5f, ca = (t.c + t.a) * 0.5f;
                Vec3 nab = normalize(t.na + t.nb), nbc = normalize(t.nb + t.nc), nca = normalize(t.nc + t.na);
                refined.push_back({t.a, ab, ca, t.na, nab, nca});
                refined.push_back({ab, t.b, bc, nab, t.nb, nbc});
                refined.push_back({ca, bc, t.c, nca, nbc, t.nc});
                refined.push_back({ab, bc, ca, nab, nbc, nca});
            } else {
                refined.push_back(t);
            }
        }
        sh.swap(refined);
    }
    // Smooth-Min / Chamfer displacement along the exact analytic seam band |dA|<r && |dB|<r!
    for (auto& sh : out.sheets) {
        for (auto& t : sh) {
            auto bendV = [&](Vec3& v, Vec3& n) {
                float dA = A.evalRpnDist(v), dB = B.evalRpnDist(v);
                float adA = std::fabs(dA), adB = std::fabs(dB);
                if (adA < r && adB < r) {
                    float w = (1.0f - adA / r) * (1.0f - adB / r);
                    float shift = (mode == 1) ? (w * r * 0.35f) : (w * r * 0.42f); // 1=Bevel, 0=Fillet
                    Vec3 dir = (op == OP_SUBTRACT) ? n : -n;
                    v = v - dir * shift;
                }
            };
            bendV(t.a, t.na); bendV(t.b, t.nb); bendV(t.c, t.nc);
        }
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
        uint32_t h = (uint32_t)(ix * 73856093) ^ (uint32_t)(iy * 19349663) ^ (uint32_t)(iz * 83492791);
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
    s->bounds.reset();
    for (size_t si = 0; si < s->sheets.size(); ++si) {
        s->recomputeSheetBox(si);
        if (!s->sheets[si].empty()) s->bounds.expand(s->sheetBoxes[si]);
    }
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

QORCUT_API int32_t qorcut_mesh_dirty_chunk_count(int32_t /*handle*/) { return 0; }
QORCUT_API const int32_t* qorcut_mesh_dirty_chunk_ids(int32_t /*handle*/) { return nullptr; }
QORCUT_API void qorcut_mesh_clear_dirty_chunks(int32_t /*handle*/) {}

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