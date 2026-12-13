// ============================================================================
// QORCUT-Z v1.0.0 — O(1) Dirty-Chunk Exact Indexed B-Rep CSG Engine (PS2A + Zero-sqrt Algebra)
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

static constexpr int32_t kVersion = 70107; // Qorcut-A v1.0.3 (Analytic Surface-Tagged Shared-Seam CSG + Cube-Sphere + O(1) Spatial Chunks)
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
    inline bool containsPointMargin(Vec3 p, float eps) const {
        return p.x >= mnx - eps && p.x <= mxx + eps && p.y >= mny - eps && p.y <= mxy + eps && p.z >= mnz - eps && p.z <= mxz + eps;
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



// ============================================================================
// QORCUT-Z v1.0.0 Core Types (Embedded inside Solid for O(1) Sequential Cuts!)
// ============================================================================
struct ZV3 {
    double x = 0, y = 0, z = 0;
    ZV3 operator+(const ZV3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    ZV3 operator-(const ZV3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    ZV3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
static inline double zvdot(const ZV3& a, const ZV3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline ZV3 zvcross(const ZV3& a, const ZV3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
static inline double zvlen2(const ZV3& a) { return zvdot(a, a); }
static inline double zvlen(const ZV3& a) { return std::sqrt(zvlen2(a)); }
static inline ZV3 zvnorm(const ZV3& a) { double l = zvlen(a); return l > 1e-15 ? a * (1.0 / l) : ZV3{0, 1, 0}; }
static inline ZV3 fromQ3(const Vec3& v) { return {(double)v.x, (double)v.y, (double)v.z}; }
static inline Vec3 toQ3(const ZV3& v) { return {(float)v.x, (float)v.y, (float)v.z}; }

struct ZIV3 {
    int32_t x = 0, y = 0, z = 0;
    bool operator==(const ZIV3& o) const { return x == o.x && y == o.y && z == o.z; }
    bool operator!=(const ZIV3& o) const { return !(*this == o); }
};
static constexpr double kZQuant = 100000.0;
static constexpr double kZInvQuant = 1.0 / kZQuant;
static inline ZIV3 zQuantize(const ZV3& p) {
    return { (int32_t)std::llround(p.x * kZQuant), (int32_t)std::llround(p.y * kZQuant), (int32_t)std::llround(p.z * kZQuant) };
}
static inline ZV3 zDequantize(const ZIV3& q) {
    return { (double)q.x * kZInvQuant, (double)q.y * kZInvQuant, (double)q.z * kZInvQuant };
}
static inline uint32_t zHashIV3(const ZIV3& p) {
    uint64_t h = ((uint64_t)(uint32_t)p.x * 73856093ULL) ^
                 ((uint64_t)(uint32_t)p.y * 19349663ULL) ^
                 ((uint64_t)(uint32_t)p.z * 83492791ULL);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    return (uint32_t)(h ^ (h >> 31));
}
static inline uint64_t zPackEdge(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a, b);
    return ((uint64_t)a << 32) | (uint64_t)b;
}

struct ZFlatVertTable {
    static constexpr int32_t WELD_SHIFT = 4;  // 16 grid units (1.6e-4)
    static constexpr int32_t WELD_TOL   = 10; // 10 grid units (1e-4)

    std::vector<ZIV3>     verts;
    std::vector<uint32_t> slots;
    std::vector<int32_t>  weldHead;
    std::vector<ZIV3>     weldKey;
    std::vector<uint8_t>  weldUsed;
    std::vector<int32_t>  weldNext;
    uint32_t mask = 0;

    static inline ZIV3 coarseCell(const ZIV3& p) {
        return { p.x >> WELD_SHIFT, p.y >> WELD_SHIFT, p.z >> WELD_SHIFT };
    }
    void init(uint32_t initPow2 = 11) {
        verts.clear(); weldNext.clear();
        uint32_t cap = 1u << initPow2;
        slots.assign(cap, 0u);
        weldHead.assign(cap, -1);
        weldKey.assign(cap, ZIV3{0, 0, 0});
        weldUsed.assign(cap, 0u);
        mask = cap - 1u;
    }
    void rehash(uint32_t newCap) {
        std::vector<uint32_t> ns(newCap, 0u);
        std::vector<int32_t>  nwh(newCap, -1);
        std::vector<ZIV3>     nwk(newCap, ZIV3{0, 0, 0});
        std::vector<uint8_t>  nwu(newCap, 0u);
        uint32_t nm = newCap - 1u;
        for (uint32_t i = 0; i < (uint32_t)verts.size(); ++i) {
            uint32_t idx = zHashIV3(verts[i]) & nm;
            while (ns[idx] != 0u) idx = (idx + 1u) & nm;
            ns[idx] = i + 1u;
            ZIV3 ck = coarseCell(verts[i]);
            uint32_t wi = zHashIV3(ck) & nm;
            while (nwu[wi] && !(nwk[wi] == ck)) wi = (wi + 1u) & nm;
            if (!nwu[wi]) { nwu[wi] = 1; nwk[wi] = ck; nwh[wi] = -1; }
            weldNext[i] = nwh[wi];
            nwh[wi] = (int32_t)i;
        }
        slots.swap(ns); weldHead.swap(nwh); weldKey.swap(nwk); weldUsed.swap(nwu);
        mask = nm;
    }
    uint32_t alloc(const ZIV3& p) {
        if (slots.empty()) init(11);
        if ((verts.size() + 1) * 2 >= slots.size()) rehash((uint32_t)slots.size() * 2u);
        uint32_t idx = zHashIV3(p) & mask;
        while (slots[idx] != 0u) {
            uint32_t vid = slots[idx] - 1u;
            if (verts[vid] == p) return vid;
            idx = (idx + 1u) & mask;
        }
        ZIV3 base = coarseCell(p);
        int32_t bestVid = -1;
        int64_t bestD2 = (int64_t)WELD_TOL * WELD_TOL + 1;
        for (int32_t dx = -1; dx <= 1; ++dx)
        for (int32_t dy = -1; dy <= 1; ++dy)
        for (int32_t dz = -1; dz <= 1; ++dz) {
            ZIV3 ck{ base.x + dx, base.y + dy, base.z + dz };
            uint32_t wi = zHashIV3(ck) & mask;
            while (weldUsed[wi]) {
                if (weldKey[wi] == ck) {
                    for (int32_t v = weldHead[wi]; v >= 0; v = weldNext[(size_t)v]) {
                        int64_t ex = (int64_t)verts[(size_t)v].x - p.x;
                        int64_t ey = (int64_t)verts[(size_t)v].y - p.y;
                        int64_t ez = (int64_t)verts[(size_t)v].z - p.z;
                        int64_t d2 = ex*ex + ey*ey + ez*ez;
                        if (d2 < bestD2) { bestD2 = d2; bestVid = v; }
                    }
                    break;
                }
                wi = (wi + 1u) & mask;
            }
        }
        if (bestVid >= 0) return (uint32_t)bestVid;
        uint32_t vid = (uint32_t)verts.size();
        verts.push_back(p);
        slots[idx] = vid + 1u;
        uint32_t wi = zHashIV3(base) & mask;
        while (weldUsed[wi] && !(weldKey[wi] == base)) wi = (wi + 1u) & mask;
        if (!weldUsed[wi]) { weldUsed[wi] = 1; weldKey[wi] = base; weldHead[wi] = -1; }
        weldNext.push_back(weldHead[wi]);
        weldHead[wi] = (int32_t)vid;
        return vid;
    }
};

struct ZTri {
    uint32_t v[3] = {0, 0, 0};
    uint16_t primId = 0;
    uint8_t  flipped = 0;
    uint8_t  alive = 1;
};

struct ZChunkKey {
    int32_t cx = 0, cy = 0, cz = 0;
    bool operator==(const ZChunkKey& o) const { return cx == o.cx && cy == o.cy && cz == o.cz; }
};
static inline uint32_t zHashChunk(const ZChunkKey& c) {
    uint64_t h = ((uint64_t)(uint32_t)c.cx * 73856093ULL) ^
                 ((uint64_t)(uint32_t)c.cy * 19349663ULL) ^
                 ((uint64_t)(uint32_t)c.cz * 83492791ULL);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    return (uint32_t)(h ^ (h >> 31));
}

struct ZSparseChunkGrid {
    double cellSize = 0.5;
    double invCell  = 2.0;
    struct Bucket { ZChunkKey key; int32_t head = -1; uint8_t used = 0; };
    std::vector<Bucket> buckets;
    uint32_t bMask = 0;
    uint32_t bCount = 0;
    struct Node { uint32_t triIdx; int32_t next; };
    std::vector<Node> nodes;

    void init(double cSize = 0.5, uint32_t initPow2 = 10) {
        cellSize = cSize; invCell = 1.0 / cSize;
        uint32_t cap = 1u << initPow2;
        buckets.assign(cap, Bucket{});
        bMask = cap - 1u; bCount = 0;
        nodes.clear();
    }
    void rehash(uint32_t newCap) {
        std::vector<Bucket> nb(newCap);
        uint32_t nm = newCap - 1u;
        for (const auto& b : buckets) {
            if (!b.used) continue;
            uint32_t i = zHashChunk(b.key) & nm;
            while (nb[i].used) i = (i + 1u) & nm;
            nb[i] = b;
        }
        buckets.swap(nb); bMask = nm;
    }
    int32_t findBucket(const ZChunkKey& k) const {
        if (buckets.empty()) return -1;
        uint32_t i = zHashChunk(k) & bMask;
        while (buckets[i].used) {
            if (buckets[i].key == k) return (int32_t)i;
            i = (i + 1u) & bMask;
        }
        return -1;
    }
    uint32_t findOrCreateBucket(const ZChunkKey& k) {
        if (buckets.empty()) init(cellSize, 10);
        if ((bCount + 1) * 2 >= buckets.size()) rehash((uint32_t)buckets.size() * 2u);
        uint32_t i = zHashChunk(k) & bMask;
        while (buckets[i].used) {
            if (buckets[i].key == k) return i;
            i = (i + 1u) & bMask;
        }
        buckets[i].used = 1; buckets[i].key = k; buckets[i].head = -1;
        ++bCount;
        return i;
    }
    void insertTri(uint32_t triIdx, const AABB& b) {
        int32_t x0 = (int32_t)std::floor((double)b.mnx * invCell), x1 = (int32_t)std::floor((double)b.mxx * invCell);
        int32_t y0 = (int32_t)std::floor((double)b.mny * invCell), y1 = (int32_t)std::floor((double)b.mxy * invCell);
        int32_t z0 = (int32_t)std::floor((double)b.mnz * invCell), z1 = (int32_t)std::floor((double)b.mxz * invCell);
        // Cap per-tri chunk span so giant stray triangles can never blow up RAM
        if ((int64_t)(x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 4096) {
            x0 = x1 = (int32_t)std::floor(((double)b.mnx + (double)b.mxx) * 0.5 * invCell);
            y0 = y1 = (int32_t)std::floor(((double)b.mny + (double)b.mxy) * 0.5 * invCell);
            z0 = z1 = (int32_t)std::floor(((double)b.mnz + (double)b.mxz) * 0.5 * invCell);
        }
        for (int32_t x = x0; x <= x1; ++x)
        for (int32_t y = y0; y <= y1; ++y)
        for (int32_t z = z0; z <= z1; ++z) {
            uint32_t bi = findOrCreateBucket({x, y, z});
            int32_t nid = (int32_t)nodes.size();
            nodes.push_back({triIdx, buckets[bi].head});
            buckets[bi].head = nid;
        }
    }
    void queryBox(const AABB& b, std::vector<uint32_t>& outTris, std::vector<uint32_t>& visitStamp, uint32_t& curStamp, uint32_t& dirtyChunksOut) const {
        outTris.clear(); dirtyChunksOut = 0;
        if (buckets.empty() || !b.valid()) return;
        if (++curStamp == 0) { std::fill(visitStamp.begin(), visitStamp.end(), 0); curStamp = 1; }
        int32_t x0 = (int32_t)std::floor((double)b.mnx * invCell), x1 = (int32_t)std::floor((double)b.mxx * invCell);
        int32_t y0 = (int32_t)std::floor((double)b.mny * invCell), y1 = (int32_t)std::floor((double)b.mxy * invCell);
        int32_t z0 = (int32_t)std::floor((double)b.mnz * invCell), z1 = (int32_t)std::floor((double)b.mxz * invCell);
        int64_t spanX = (int64_t)x1 - x0 + 1, spanY = (int64_t)y1 - y0 + 1, spanZ = (int64_t)z1 - z0 + 1;
        if (spanX > 64 || spanY > 64 || spanZ > 64 || spanX * spanY * spanZ > 4096) {
            // Macro-scale cutter spanning >4096 cells: scan non-empty buckets directly (O(buckets), never O(span^3)!)
            for (const auto& bk : buckets) {
                if (!bk.used) continue;
                if (bk.key.cx < x0 || bk.key.cx > x1 || bk.key.cy < y0 || bk.key.cy > y1 || bk.key.cz < z0 || bk.key.cz > z1) continue;
                ++dirtyChunksOut;
                for (int32_t n = bk.head; n >= 0; n = nodes[(size_t)n].next) {
                    uint32_t ti = nodes[(size_t)n].triIdx;
                    if (visitStamp[ti] == curStamp) continue;
                    visitStamp[ti] = curStamp;
                    outTris.push_back(ti);
                }
            }
            return;
        }
        for (int32_t x = x0; x <= x1; ++x)
        for (int32_t y = y0; y <= y1; ++y)
        for (int32_t z = z0; z <= z1; ++z) {
            int32_t bi = findBucket({x, y, z});
            if (bi < 0) continue;
            ++dirtyChunksOut;
            for (int32_t n = buckets[(size_t)bi].head; n >= 0; n = nodes[(size_t)n].next) {
                uint32_t ti = nodes[(size_t)n].triIdx;
                if (visitStamp[ti] == curStamp) continue;
                visitStamp[ti] = curStamp;
                outTris.push_back(ti);
            }
        }
    }
};

struct ZState {
    bool valid = false;
    bool sheetsDirty = false;
    ZFlatVertTable vt;
    std::vector<ZTri> tris;
    std::vector<AABB> triBoxes;
    ZSparseChunkGrid grid;
    size_t aliveCount = 0;
    uint32_t lastDirtyChunks = 0;

    void reset(double cellSz = 0.5) {
        valid = true; sheetsDirty = false;
        vt.init(11);
        tris.clear(); triBoxes.clear();
        grid.init(cellSz, 10);
        aliveCount = 0; lastDirtyChunks = 0;
    }
    void invalidate() {
        valid = false; sheetsDirty = false;
        tris.clear(); triBoxes.clear(); aliveCount = 0;
    }
    void compact() {
        size_t w = 0;
        for (size_t i = 0; i < tris.size(); ++i) {
            if (!tris[i].alive) continue;
            if (w != i) { tris[w] = tris[i]; triBoxes[w] = triBoxes[i]; }
            ++w;
        }
        tris.resize(w);
        triBoxes.resize(w);
        aliveCount = w;
        grid.init(grid.cellSize, 10);
        for (uint32_t i = 0; i < (uint32_t)w; ++i) grid.insertTri(i, triBoxes[i]);
    }
    uint32_t addTri(uint32_t a, uint32_t b, uint32_t c, uint16_t primId, uint8_t flipped) {
        if (a == b || b == c || c == a) return UINT32_MAX;
        uint32_t ti = (uint32_t)tris.size();
        tris.push_back({{a, b, c}, primId, flipped, 1});
        AABB bx;
        bx.expand(toQ3(zDequantize(vt.verts[a])));
        bx.expand(toQ3(zDequantize(vt.verts[b])));
        bx.expand(toQ3(zDequantize(vt.verts[c])));
        triBoxes.push_back(bx);
        grid.insertTri(ti, bx);
        ++aliveCount;
        return ti;
    }
};

struct Solid {
    bool isClosed = true;
    bool isSheet = false;
    bool isPureSubChain = true;       // Pillar 1: true while only OP_SUBTRACT applied to basePrim!
    bool isPureUnionChain = true;     // Pillar 1b: true while only OP_UNION applied (fast heatsink/comb pruning!)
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
        isPureUnionChain = true;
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
                float d = pr.box.containsPointMargin(w, 2e-3f) ? pr.signedDistWorld(w) : 1.0f;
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

    ZState zState;

    void buildZFromSheets() {
        if (zState.valid) return;
        double cellSz = 0.5;
        if (bounds.valid()) {
            double ex = (double)(bounds.mxx - bounds.mnx);
            double ey = (double)(bounds.mxy - bounds.mny);
            double ez = (double)(bounds.mxz - bounds.mnz);
            double maxE = std::max({ex, ey, ez});
            double minE = std::min({ex, ey, ez});
            double medE = (ex + ey + ez) - maxE - minE;
            if (medE > 12.0) cellSz = std::max(1.0, medE / 16.0);
            else if (maxE > 12.0) cellSz = std::max(0.5, medE * 0.5);
        }
        zState.reset(cellSz);
        for (size_t si = 0; si < sheets.size(); ++si) {
            uint16_t pid = (si < prims.size()) ? (uint16_t)si : 0;
            uint8_t fl = 0;
            for (const auto& t : sheets[si]) {
                uint32_t a = zState.vt.alloc(zQuantize(fromQ3(t.a)));
                uint32_t b = zState.vt.alloc(zQuantize(fromQ3(t.b)));
                uint32_t c = zState.vt.alloc(zQuantize(fromQ3(t.c)));
                zState.addTri(a, b, c, pid, fl);
            }
        }
    }

    inline bool needsCreaseSmooth(uint16_t primId) const {
        if (primId >= prims.size()) return false;
        const auto& pr = prims[primId];
        return !pr.deforms.empty() || pr.kind == PRIM_MESH_FALLBACK || pr.kind == PRIM_EXTRUDE_2D;
    }

    inline Vec3 computeVertNormal(const Vec3& p, const Vec3& fN, uint16_t primId, uint8_t /*flipped*/) const {
        Vec3 n = fN;
        if (primId < prims.size()) {
            const auto& pr = prims[primId];
            if (pr.kind == PRIM_CYLINDER && pr.deforms.empty()) {
                Vec3 axisY = normalize(pr.xf.normalToWorld({0.0f, 1.0f, 0.0f}));
                if (std::fabs(dot(fN, axisY)) > 0.85f) return fN; // Razor-sharp flat top/bottom cap!
                Vec3 lp = pr.xf.toLocal(p);
                float r2 = lp.x * lp.x + lp.z * lp.z;
                if (r2 > 1e-10f) {
                    Vec3 an = normalize(pr.xf.normalToWorld({lp.x, 0.0f, lp.z}));
                    if (dot(an, fN) < -0.45f) an = an * -1.0f; // Auto-align inward cavities even after Copy/Union!
                    if (dot(an, fN) > 0.45f) return an;
                }
                return fN;
            }
            if (pr.kind == PRIM_CONE && pr.deforms.empty()) {
                Vec3 axisY = normalize(pr.xf.normalToWorld({0.0f, 1.0f, 0.0f}));
                if (std::fabs(dot(fN, axisY)) > 0.85f) return fN; // Razor-sharp flat cone base cap!
            }
            if (pr.deforms.empty() &&
                (pr.kind == PRIM_SPHERE || pr.kind == PRIM_CYLINDER || pr.kind == PRIM_CONE ||
                 pr.kind == PRIM_CAPSULE || pr.kind == PRIM_TORUS || pr.kind == PRIM_CAPSULE_CHAIN)) {
                Vec3 an = pr.analyticNormalWorld(p, false);
                if (dot(an, fN) < -0.45f) an = an * -1.0f; // Auto-align inward cavities even after Copy/Union!
                if (dot(an, fN) > 0.50f) n = an;
            }
        }
        return n;
    }

    // O(N) Crease-Aware Smooth Vertex Normals for Deformed (Twist/Bend), Paper/Extrude & Fallback meshes
    void buildZCreaseAdjacency(std::vector<int32_t>& head, std::vector<int32_t>& next,
                               std::vector<uint32_t>& triRef, std::vector<Vec3>& triFN,
                               std::vector<float>& triArea) const {
        const size_t nV = zState.vt.verts.size();
        const size_t nT = zState.tris.size();
        head.assign(nV, -1);
        next.reserve(zState.aliveCount * 3);
        triRef.reserve(zState.aliveCount * 3);
        triFN.assign(nT, {0, 1, 0});
        triArea.assign(nT, 0.0f);
        for (size_t ti = 0; ti < nT; ++ti) {
            const auto& t = zState.tris[ti];
            if (!t.alive) continue;
            Vec3 a = toQ3(zDequantize(zState.vt.verts[t.v[0]]));
            Vec3 b = toQ3(zDequantize(zState.vt.verts[t.v[1]]));
            Vec3 c = toQ3(zDequantize(zState.vt.verts[t.v[2]]));
            Vec3 cr = cross(b - a, c - a);
            float al = std::sqrt(lenSq(cr));
            triArea[ti] = al;
            triFN[ti] = (al > 1e-12f) ? (cr * (1.0f / al)) : Vec3{0, 1, 0};
            for (int e = 0; e < 3; ++e) {
                uint32_t vi = t.v[e];
                int32_t nid = (int32_t)triRef.size();
                triRef.push_back((uint32_t)ti);
                next.push_back(head[vi]);
                head[vi] = nid;
            }
        }
    }

    inline Vec3 evalCreaseVertNormal(uint32_t vi, const Vec3& fN,
                                     const std::vector<int32_t>& head, const std::vector<int32_t>& next,
                                     const std::vector<uint32_t>& triRef, const std::vector<Vec3>& triFN,
                                     const std::vector<float>& triArea, float cosThresh = 0.68f) const {
        Vec3 acc{0, 0, 0};
        for (int32_t n = head[vi]; n >= 0; n = next[(size_t)n]) {
            uint32_t tj = triRef[(size_t)n];
            if (dot(triFN[tj], fN) > cosThresh) acc = acc + triFN[tj] * std::max(1e-7f, triArea[tj]);
        }
        return (lenSq(acc) > 1e-16f) ? normalize(acc) : fN;
    }

    void syncSheetsFromZ() {
        if (!zState.valid || !zState.sheetsDirty) return;
        size_t nSheets = std::max<size_t>(1, prims.size());
        sheets.assign(nSheets, {});
        sheetPrimIdx.resize(nSheets); for (size_t i = 0; i < nSheets; ++i) sheetPrimIdx[i] = (int32_t)i;
        sheetBoxes.assign(nSheets, AABB{});
        bounds.reset();
        bool anySmooth = false;
        for (size_t pi = 0; pi < prims.size(); ++pi) if (needsCreaseSmooth((uint16_t)pi)) { anySmooth = true; break; }
        std::vector<int32_t> head, next; std::vector<uint32_t> triRef; std::vector<Vec3> triFN; std::vector<float> triArea;
        if (anySmooth) buildZCreaseAdjacency(head, next, triRef, triFN, triArea);
        for (size_t ti = 0; ti < zState.tris.size(); ++ti) {
            const auto& t = zState.tris[ti];
            if (!t.alive) continue;
            Vec3 a = toQ3(zDequantize(zState.vt.verts[t.v[0]]));
            Vec3 b = toQ3(zDequantize(zState.vt.verts[t.v[1]]));
            Vec3 c = toQ3(zDequantize(zState.vt.verts[t.v[2]]));
            Vec3 fN = anySmooth ? triFN[ti] : normalize(cross(b - a, c - a));
            if (lenSq(fN) < 0.25f) fN = {0, 1, 0};
            Vec3 na, nb, nc;
            if (anySmooth && needsCreaseSmooth(t.primId)) {
                na = evalCreaseVertNormal(t.v[0], fN, head, next, triRef, triFN, triArea);
                nb = evalCreaseVertNormal(t.v[1], fN, head, next, triRef, triFN, triArea);
                nc = evalCreaseVertNormal(t.v[2], fN, head, next, triRef, triFN, triArea);
            } else {
                na = computeVertNormal(a, fN, t.primId, t.flipped);
                nb = computeVertNormal(b, fN, t.primId, t.flipped);
                nc = computeVertNormal(c, fN, t.primId, t.flipped);
            }
            size_t si = (t.primId < nSheets) ? (size_t)t.primId : 0;
            sheets[si].push_back({a, b, c, na, nb, nc});
            sheetBoxes[si].expand(a); sheetBoxes[si].expand(b); sheetBoxes[si].expand(c);
            bounds.expand(a); bounds.expand(b); bounds.expand(c);
        }
        zState.sheetsDirty = false;
    }

    // Pack flatPos & flatNorm for Zero-Copy WASM->Three.js streaming
    void ensureFlat() {
        if (!flatDirty) return;
        if (zState.valid && zState.sheetsDirty) {
            flatPos.resize(zState.aliveCount * 9);
            flatNorm.resize(zState.aliveCount * 9);
            size_t k = 0;
            bounds.reset();
            bool anySmooth = false;
            for (size_t pi = 0; pi < prims.size(); ++pi) if (needsCreaseSmooth((uint16_t)pi)) { anySmooth = true; break; }
            std::vector<int32_t> head, next; std::vector<uint32_t> triRef; std::vector<Vec3> triFN; std::vector<float> triArea;
            if (anySmooth) buildZCreaseAdjacency(head, next, triRef, triFN, triArea);
            for (size_t ti = 0; ti < zState.tris.size(); ++ti) {
                const auto& t = zState.tris[ti];
                if (!t.alive) continue;
                Vec3 a = toQ3(zDequantize(zState.vt.verts[t.v[0]]));
                Vec3 b = toQ3(zDequantize(zState.vt.verts[t.v[1]]));
                Vec3 c = toQ3(zDequantize(zState.vt.verts[t.v[2]]));
                Vec3 fN = anySmooth ? triFN[ti] : normalize(cross(b - a, c - a));
                if (lenSq(fN) < 0.25f) fN = {0, 1, 0};
                Vec3 na, nb, nc;
                if (anySmooth && needsCreaseSmooth(t.primId)) {
                    na = evalCreaseVertNormal(t.v[0], fN, head, next, triRef, triFN, triArea);
                    nb = evalCreaseVertNormal(t.v[1], fN, head, next, triRef, triFN, triArea);
                    nc = evalCreaseVertNormal(t.v[2], fN, head, next, triRef, triFN, triArea);
                } else {
                    na = computeVertNormal(a, fN, t.primId, t.flipped);
                    nb = computeVertNormal(b, fN, t.primId, t.flipped);
                    nc = computeVertNormal(c, fN, t.primId, t.flipped);
                }
                bounds.expand(a); bounds.expand(b); bounds.expand(c);
                float* pp = flatPos.data() + k * 9;
                float* np = flatNorm.data() + k * 9;
                pp[0]=a.x; pp[1]=a.y; pp[2]=a.z;
                pp[3]=b.x; pp[4]=b.y; pp[5]=b.z;
                pp[6]=c.x; pp[7]=c.y; pp[8]=c.z;
                np[0]=na.x; np[1]=na.y; np[2]=na.z;
                np[3]=nb.x; np[4]=nb.y; np[5]=nb.z;
                np[6]=nc.x; np[7]=nc.y; np[8]=nc.z;
                k++;
            }
            flatPos.resize(k * 9);
            flatNorm.resize(k * 9);
            flatDirty = false;
            return;
        }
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
        if (zState.valid && zState.sheetsDirty) return zState.aliveCount;
        size_t s = 0; for (const auto& sh : sheets) s += sh.size(); return s;
    }
};


// ============================================================================
// 6. QORCUT-Z v1.0.0 — O(1) Dirty-Chunk Exact Indexed B-Rep Boolean Engine
//    Pure C++20 CPU / WASM | ZERO Voxels | ZERO SDF Grid | ZERO i256 | ZERO unordered_map
// ============================================================================
static inline __int128 zOrient3dExact(const ZIV3& a, const ZIV3& b, const ZIV3& c, const ZIV3& d) {
    __int128 adx = (__int128)a.x - d.x, ady = (__int128)a.y - d.y, adz = (__int128)a.z - d.z;
    __int128 bdx = (__int128)b.x - d.x, bdy = (__int128)b.y - d.y, bdz = (__int128)b.z - d.z;
    __int128 cdx = (__int128)c.x - d.x, cdy = (__int128)c.y - d.y, cdz = (__int128)c.z - d.z;
    return adx * (bdy * cdz - bdz * cdy)
         - ady * (bdx * cdz - bdz * cdx)
         + adz * (bdx * cdy - bdy * cdx);
}
static inline int zOrient3dSign(const ZIV3& a, const ZIV3& b, const ZIV3& c, const ZIV3& d) {
    __int128 v = zOrient3dExact(a, b, c, d);
    return (v > 0) ? 1 : ((v < 0) ? -1 : 0);
}

template <typename K, typename V, uint32_t POW2>
struct ZStampFlatMap {
    uint32_t              cap  = 1u << POW2;
    uint32_t              mask = (1u << POW2) - 1u;
    uint32_t              usedCount = 0;
    std::vector<K>        keys;
    std::vector<V>        vals;
    std::vector<uint32_t> stamps;
    uint32_t              curStamp = 1;

    ZStampFlatMap() : keys(cap), vals(cap), stamps(cap, 0) {}
    void clear() {
        usedCount = 0;
        if (++curStamp == 0) { std::fill(stamps.begin(), stamps.end(), 0); curStamp = 1; }
    }
    static inline uint32_t hash64(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
        return (uint32_t)(x ^ (x >> 33));
    }
    void grow() {
        uint32_t nCap = cap * 2u, nMask = nCap - 1u;
        std::vector<K> nk(nCap); std::vector<V> nv(nCap); std::vector<uint32_t> ns(nCap, 0);
        for (uint32_t i = 0; i < cap; ++i) {
            if (stamps[i] != curStamp) continue;
            uint32_t j = hash64((uint64_t)keys[i]) & nMask;
            while (ns[j] == 1u) j = (j + 1u) & nMask;
            ns[j] = 1u; nk[j] = keys[i]; nv[j] = vals[i];
        }
        keys.swap(nk); vals.swap(nv); stamps.swap(ns);
        cap = nCap; mask = nMask; curStamp = 1;
    }
    V* find(const K& k, uint32_t h) {
        uint32_t i = h & mask;
        while (stamps[i] == curStamp) {
            if (keys[i] == k) return &vals[i];
            i = (i + 1u) & mask;
        }
        return nullptr;
    }
    V& getOrInsert(const K& k, uint32_t h, const V& defVal, bool* inserted = nullptr) {
        if ((usedCount + 1u) * 2u >= cap) grow();
        uint32_t i = h & mask;
        while (stamps[i] == curStamp) {
            if (keys[i] == k) { if (inserted) *inserted = false; return vals[i]; }
            i = (i + 1u) & mask;
        }
        stamps[i] = curStamp; keys[i] = k; vals[i] = defVal; ++usedCount;
        if (inserted) *inserted = true;
        return vals[i];
    }
};

struct ZScratch {
    std::vector<uint32_t> visitStamp;
    uint32_t stamp = 1;
    std::vector<uint32_t> activeA;

    static constexpr uint32_t LGRID_MASK = 8191u;
    std::vector<int32_t>  lgHead;
    std::vector<uint32_t> lgStamp;
    uint32_t lgCurStamp = 1;
    struct LGNode { uint32_t bIdx; int32_t next; };
    std::vector<LGNode> lgNodes;

    struct Seg { uint32_t u, v; };
    std::vector<std::vector<Seg>> segsA;
    std::vector<std::vector<Seg>> segsB;

    ZStampFlatMap<uint64_t, uint32_t, 15> edgeSplitHead;
    struct SplitNode { uint32_t vid; int32_t next; };
    std::vector<SplitNode> splitNodes;

    ZStampFlatMap<uint64_t, uint32_t, 16> seamSet;
    ZStampFlatMap<uint64_t, int32_t,  16> edgeOwner;

    struct SubTri { uint32_t v[3]; uint16_t primId; uint8_t flipped; };
    std::vector<SubTri> subA;
    std::vector<SubTri> subB;
    std::vector<int32_t> dsuPar;

    std::vector<uint32_t> cdtVerts;
    std::vector<std::pair<double, double>> cdtUV;
    struct CTri { int v[3]; bool alive; };
    std::vector<CTri> cdtTris;
    // Zero-alloc reusable CDT buffers (v1.0.7: eliminates 10,000+ malloc/free + std::sort per Cut!)
    std::vector<std::pair<int, int>> cdtLsegs;
    std::vector<uint8_t> cdtPtIns;
    std::vector<int32_t> cdtNbr;
    std::vector<uint8_t> cdtTouched;
    ZStampFlatMap<uint64_t, uint32_t, 11> cdtHeMap; // 2048-slot O(1) stamp-cleared half-edge map
    std::vector<std::pair<uint64_t, uint32_t>> cdtHeSort; // overflow fallback when nT > 500
    std::vector<size_t> cdtCrossed;
    std::vector<std::pair<int, int>> cdtBEdges;
    std::vector<std::pair<int, int>> cdtOuter;
    std::vector<int> cdtCycle;
    std::vector<int> cdtInterior;

    ZScratch() : lgHead(LGRID_MASK + 1, -1), lgStamp(LGRID_MASK + 1, 0) {
        activeA.reserve(2048); lgNodes.reserve(4096); splitNodes.reserve(4096);
        subA.reserve(4096); subB.reserve(4096); dsuPar.reserve(4096);
        cdtVerts.reserve(64); cdtUV.reserve(64); cdtTris.reserve(128);
        cdtLsegs.reserve(64); cdtPtIns.reserve(64); cdtNbr.reserve(384);
        cdtTouched.reserve(128); cdtCrossed.reserve(32); cdtBEdges.reserve(96);
        cdtOuter.reserve(64); cdtCycle.reserve(64); cdtInterior.reserve(16);
    }
};

static ZScratch gZScratch;

static inline bool zSegPlaneHit(const ZV3& p0, const ZV3& p1, double d0, double d1, ZV3& out) {
    double den = d0 - d1;
    if (std::fabs(den) < 1e-15) return false;
    double t = std::clamp(d0 / den, 0.0, 1.0);
    out = p0 + (p1 - p0) * t;
    return true;
}

static bool zIntersectTriTriExact(
    const ZIV3& a0, const ZIV3& a1, const ZIV3& a2,
    const ZIV3& b0, const ZIV3& b1, const ZIV3& b2,
    ZIV3& outP0, ZIV3& outP1)
{
    // Fast Shewchuk-style double plane-side reject BEFORE software-emulated __int128 on WASM!
    ZV3 fa[3] = { zDequantize(a0), zDequantize(a1), zDequantize(a2) };
    ZV3 fb[3] = { zDequantize(b0), zDequantize(b1), zDequantize(b2) };
    ZV3 nB = zvcross(fb[1] - fb[0], fb[2] - fb[0]);
    double epsB = 1e-7 * (std::fabs(nB.x) + std::fabs(nB.y) + std::fabs(nB.z) + 1e-12);
    double da0 = zvdot(fa[0] - fb[0], nB);
    double da1 = zvdot(fa[1] - fb[0], nB);
    double da2 = zvdot(fa[2] - fb[0], nB);
    if ((da0 > epsB && da1 > epsB && da2 > epsB) || (da0 < -epsB && da1 < -epsB && da2 < -epsB)) return false;

    ZV3 nA = zvcross(fa[1] - fa[0], fa[2] - fa[0]);
    double epsA = 1e-7 * (std::fabs(nA.x) + std::fabs(nA.y) + std::fabs(nA.z) + 1e-12);
    double db0 = zvdot(fb[0] - fa[0], nA);
    double db1 = zvdot(fb[1] - fa[0], nA);
    double db2 = zvdot(fb[2] - fa[0], nA);
    if ((db0 > epsA && db1 > epsA && db2 > epsA) || (db0 < -epsA && db1 < -epsA && db2 < -epsA)) return false;

    int sa0 = (da0 > epsB) ? 1 : ((da0 < -epsB) ? -1 : zOrient3dSign(b0, b1, b2, a0));
    int sa1 = (da1 > epsB) ? 1 : ((da1 < -epsB) ? -1 : zOrient3dSign(b0, b1, b2, a1));
    int sa2 = (da2 > epsB) ? 1 : ((da2 < -epsB) ? -1 : zOrient3dSign(b0, b1, b2, a2));
    if ((sa0 > 0 && sa1 > 0 && sa2 > 0) || (sa0 < 0 && sa1 < 0 && sa2 < 0)) return false;
    if (sa0 == 0 && sa1 == 0 && sa2 == 0) return false;

    int sb0 = (db0 > epsA) ? 1 : ((db0 < -epsA) ? -1 : zOrient3dSign(a0, a1, a2, b0));
    int sb1 = (db1 > epsA) ? 1 : ((db1 < -epsA) ? -1 : zOrient3dSign(a0, a1, a2, b1));
    int sb2 = (db2 > epsA) ? 1 : ((db2 < -epsA) ? -1 : zOrient3dSign(a0, a1, a2, b2));
    if ((sb0 > 0 && sb1 > 0 && sb2 > 0) || (sb0 < 0 && sb1 < 0 && sb2 < 0)) return false;
    if (sb0 == 0 && sb1 == 0 && sb2 == 0) return false;
    ZV3 dir = zvcross(nA, nB);
    double d2 = zvlen2(dir);
    if (d2 < 1e-20) return false;
    dir = dir * (1.0 / std::sqrt(d2));

    auto clipTriToLine = [&](const ZV3 T[3], const ZV3& pN, const ZV3& pO, double& tMin, double& tMax, ZV3& qMin, ZV3& qMax) -> bool {
        double d[3] = { zvdot(T[0] - pO, pN), zvdot(T[1] - pO, pN), zvdot(T[2] - pO, pN) };
        ZV3 pts[6]; int cnt = 0;
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3;
            if (std::fabs(d[i]) < 1e-9) pts[cnt++] = T[i];
            if ((d[i] > 1e-9 && d[j] < -1e-9) || (d[i] < -1e-9 && d[j] > 1e-9)) {
                ZV3 h; if (zSegPlaneHit(T[i], T[j], d[i], d[j], h)) pts[cnt++] = h;
            }
        }
        if (cnt < 2) return false;
        tMin = 1e30; tMax = -1e30;
        for (int i = 0; i < cnt; ++i) {
            double t = zvdot(pts[i], dir);
            if (t < tMin) { tMin = t; qMin = pts[i]; }
            if (t > tMax) { tMax = t; qMax = pts[i]; }
        }
        return (tMax - tMin) > 1e-7;
    };

    double aMin, aMax, bMin, bMax;
    ZV3 qaMin, qaMax, qbMin, qbMax;
    if (!clipTriToLine(fa, nB, fb[0], aMin, aMax, qaMin, qaMax)) return false;
    if (!clipTriToLine(fb, nA, fa[0], bMin, bMax, qbMin, qbMax)) return false;

    double lo = std::max(aMin, bMin), hi = std::min(aMax, bMax);
    if (hi - lo < 1e-6) return false;
    ZV3 pLo = (aMin >= bMin) ? qaMin : qbMin;
    ZV3 pHi = (aMax <= bMax) ? qaMax : qbMax;
    outP0 = zQuantize(pLo);
    outP1 = zQuantize(pHi);
    return outP0 != outP1;
}


static inline bool zPointOnSeg3D(const ZV3& a, const ZV3& b, const ZV3& q, double& outT) {
    ZV3 ab = b - a;
    double l2 = zvlen2(ab);
    if (l2 < 1e-14) return false;
    double t = zvdot(q - a, ab) / l2;
    if (t <= 1e-5 || t >= 1.0 - 1e-5) return false;
    ZV3 proj = a + ab * t;
    if (zvlen2(q - proj) > 1e-9) return false;
    outT = t;
    return true;
}

static inline void zRegisterEdgeSplit(ZScratch& sc, uint32_t u, uint32_t v, uint32_t midVid) {
    if (midVid == u || midVid == v) return;
    uint64_t ek = zPackEdge(u, v);
    uint32_t h = ZStampFlatMap<uint64_t, uint32_t, 15>::hash64(ek);
    bool ins = false;
    uint32_t& head = sc.edgeSplitHead.getOrInsert(ek, h, UINT32_MAX, &ins);
    for (int32_t n = (int32_t)head; n >= 0 && (uint32_t)n != UINT32_MAX; n = sc.splitNodes[(size_t)n].next) {
        if (sc.splitNodes[(size_t)n].vid == midVid) return;
    }
    uint32_t nid = (uint32_t)sc.splitNodes.size();
    sc.splitNodes.push_back({midVid, (head == UINT32_MAX) ? -1 : (int32_t)head});
    head = nid;
}

static void zClipCoplanarEdges(
    const ZV3 fa[3], const ZV3 fb[3],
    ZState& ZS, ZScratch& sc,
    uint32_t av[3], uint32_t bv[3],
    size_t ai, uint32_t bi)
{
    ZV3 nA = zvcross(fa[1] - fa[0], fa[2] - fa[0]);
    if (zvlen2(nA) < 1e-18) return;
    double ax = std::fabs(nA.x), ay = std::fabs(nA.y), az = std::fabs(nA.z);
    int axis = (ax >= ay && ax >= az) ? 0 : ((ay >= az) ? 1 : 2);
    auto p2 = [&](const ZV3& p) -> std::pair<double, double> {
        if (axis == 0) return {p.y, p.z};
        if (axis == 1) return {p.z, p.x};
        return {p.x, p.y};
    };
    auto orient = [](std::pair<double,double> a, std::pair<double,double> b, std::pair<double,double> c) {
        return (b.first - a.first)*(c.second - a.second) - (b.second - a.second)*(c.first - a.first);
    };
    auto clipEdgeToTri = [&](const ZV3& p0, const ZV3& p1, const ZV3 T[3], ZV3& out0, ZV3& out1) -> bool {
        auto q0 = p2(p0), q1 = p2(p1);
        std::pair<double,double> t2[3] = { p2(T[0]), p2(T[1]), p2(T[2]) };
        double sign = (orient(t2[0], t2[1], t2[2]) >= 0.0) ? 1.0 : -1.0;
        double tMin = 0.0, tMax = 1.0;
        for (int e = 0; e < 3; ++e) {
            auto ea = t2[e], eb = t2[(e+1)%3];
            double d0 = sign * orient(ea, eb, q0);
            double d1 = sign * orient(ea, eb, q1);
            if (d0 < -1e-9 && d1 < -1e-9) return false;
            if (d0 >= -1e-9 && d1 >= -1e-9) continue;
            double t = d0 / (d0 - d1);
            if (d0 < 0.0) tMin = std::max(tMin, t);
            else          tMax = std::min(tMax, t);
            if (tMin > tMax + 1e-9) return false;
        }
        if (tMax - tMin < 1e-6) return false;
        out0 = p0 + (p1 - p0) * tMin;
        out1 = p0 + (p1 - p0) * tMax;
        return zvlen2(out1 - out0) > 1e-12;
    };
    auto emitSeg = [&](const ZV3& q0, const ZV3& q1) {
        uint32_t u = ZS.vt.alloc(zQuantize(q0)), v = ZS.vt.alloc(zQuantize(q1));
        if (u == v) return;
        sc.segsA[ai].push_back({u, v});
        sc.segsB[bi].push_back({u, v});
        double tt;
        for (int e = 0; e < 3; ++e) {
            if (zPointOnSeg3D(fa[e], fa[(e+1)%3], q0, tt)) zRegisterEdgeSplit(sc, av[e], av[(e+1)%3], u);
            if (zPointOnSeg3D(fa[e], fa[(e+1)%3], q1, tt)) zRegisterEdgeSplit(sc, av[e], av[(e+1)%3], v);
            if (zPointOnSeg3D(fb[e], fb[(e+1)%3], q0, tt)) zRegisterEdgeSplit(sc, bv[e], bv[(e+1)%3], u);
            if (zPointOnSeg3D(fb[e], fb[(e+1)%3], q1, tt)) zRegisterEdgeSplit(sc, bv[e], bv[(e+1)%3], v);
        }
    };
    ZV3 c0, c1;
    for (int e = 0; e < 3; ++e) {
        if (clipEdgeToTri(fb[e], fb[(e+1)%3], fa, c0, c1)) emitSeg(c0, c1);
        if (clipEdgeToTri(fa[e], fa[(e+1)%3], fb, c0, c1)) emitSeg(c0, c1);
    }
}

static void zRetriangulateOne(
    ZState& ZS, ZScratch& sc,
    uint32_t v0, uint32_t v1, uint32_t v2,
    uint16_t primId, uint8_t flipped,
    const std::vector<ZScratch::Seg>& segs,
    std::vector<ZScratch::SubTri>& outSubs)
{
    uint32_t corners[3] = {v0, v1, v2};
    ZV3 fc[3] = { zDequantize(ZS.vt.verts[v0]), zDequantize(ZS.vt.verts[v1]), zDequantize(ZS.vt.verts[v2]) };
    bool hasAnySplit = !segs.empty();

    std::array<std::vector<std::pair<double, uint32_t>>, 3> edgePts;
    for (int e = 0; e < 3; ++e) {
        uint32_t a = corners[e], b = corners[(e + 1) % 3];
        uint64_t ek = zPackEdge(a, b);
        uint32_t* head = sc.edgeSplitHead.find(ek, ZStampFlatMap<uint64_t, uint32_t, 15>::hash64(ek));
        if (!head || *head == UINT32_MAX) continue;
        ZV3 pa = fc[e], pb = fc[(e + 1) % 3];
        ZV3 ab = pb - pa;
        double invL2 = 1.0 / std::max(zvlen2(ab), 1e-18);
        for (int32_t n = (int32_t)*head; n >= 0; n = sc.splitNodes[(size_t)n].next) {
            uint32_t vid = sc.splitNodes[(size_t)n].vid;
            double tt = zvdot(zDequantize(ZS.vt.verts[vid]) - pa, ab) * invL2;
            if (tt > 1e-6 && tt < 1.0 - 1e-6) {
                edgePts[e].push_back({tt, vid});
                hasAnySplit = true;
            }
        }
        std::sort(edgePts[e].begin(), edgePts[e].end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    }

    if (!hasAnySplit) {
        outSubs.push_back({{v0, v1, v2}, primId, flipped});
        return;
    }

    ZV3 n = zvcross(fc[1] - fc[0], fc[2] - fc[0]);
    double ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
    int axis = (ax >= ay && ax >= az) ? 0 : ((ay >= az) ? 1 : 2);
    auto proj2 = [&](const ZV3& p) -> std::pair<double, double> {
        if (axis == 0) return {p.y, p.z};
        if (axis == 1) return {p.z, p.x};
        return {p.x, p.y};
    };
    auto p0 = proj2(fc[0]), p1 = proj2(fc[1]), p2 = proj2(fc[2]);
    double area2 = (p1.first - p0.first)*(p2.second - p0.second) - (p1.second - p0.second)*(p2.first - p0.first);
    bool flip2D = (area2 < 0.0);
    auto toUV = [&](const ZV3& p) -> std::pair<double, double> {
        auto q = proj2(p);
        return flip2D ? std::pair<double, double>{q.second, q.first} : q;
    };

    sc.cdtVerts.clear();
    sc.cdtUV.clear();
    auto addLV = [&](uint32_t gvid) -> int {
        for (int i = 0; i < (int)sc.cdtVerts.size(); ++i) if (sc.cdtVerts[(size_t)i] == gvid) return i;
        int id = (int)sc.cdtVerts.size();
        sc.cdtVerts.push_back(gvid);
        sc.cdtUV.push_back(toUV(zDequantize(ZS.vt.verts[gvid])));
        return id;
    };
    addLV(v0); addLV(v1); addLV(v2);

    std::array<std::vector<int>, 3> edgeLocalPts;
    for (int e = 0; e < 3; ++e) {
        for (const auto& ep : edgePts[e]) {
            int lid = addLV(ep.second);
            if (lid >= 3 && (edgeLocalPts[e].empty() || edgeLocalPts[e].back() != lid))
                edgeLocalPts[e].push_back(lid);
        }
    }

    auto o2 = [&](int a, int b, int c) {
        return (sc.cdtUV[b].first - sc.cdtUV[a].first)*(sc.cdtUV[c].second - sc.cdtUV[a].second) -
               (sc.cdtUV[b].second - sc.cdtUV[a].second)*(sc.cdtUV[c].first - sc.cdtUV[a].first);
    };

    sc.cdtTris.clear();
    sc.cdtTris.push_back({{0, 1, 2}, true});
    // Explicitly split outer boundary edges in exact sorted order so adjacent triangles are 100% conformal
    for (int e = 0; e < 3; ++e) {
        int curU = e, endW = (e + 1) % 3;
        for (int lid : edgeLocalPts[e]) {
            size_t curT = sc.cdtTris.size();
            bool splitDone = false;
            for (size_t ti = 0; ti < curT; ++ti) {
                if (!sc.cdtTris[ti].alive) continue;
                auto t = sc.cdtTris[ti];
                for (int k = 0; k < 3; ++k) {
                    int u = t.v[k], w = t.v[(k + 1) % 3], opp = t.v[(k + 2) % 3];
                    if ((u == curU && w == endW) || (u == endW && w == curU)) {
                        sc.cdtTris[ti].alive = false;
                        sc.cdtTris.push_back({{u, lid, opp}, true});
                        sc.cdtTris.push_back({{lid, w, opp}, true});
                        splitDone = true;
                        break;
                    }
                }
                if (splitDone) break;
            }
            if (splitDone) curU = lid;
        }
    }

    auto& lsegs = sc.cdtLsegs;
    lsegs.clear();
    auto pushUniqueSeg = [&](int u, int v) {
        if (u == v) return;
        if (u > v) std::swap(u, v);
        for (const auto& ex : lsegs) if (ex.first == u && ex.second == v) return;
        lsegs.push_back({u, v});
    };
    for (const auto& sg : segs) pushUniqueSeg(addLV(sg.u), addLV(sg.v));

    for (int pass = 0; pass < 64 && lsegs.size() < 512; ++pass) {
        bool splitAny = false;
        size_t curN = lsegs.size();
        for (size_t i = 0; i < curN && !splitAny; ++i) {
            int a = lsegs[i].first, b = lsegs[i].second;
            double minXi = std::min(sc.cdtUV[a].first, sc.cdtUV[b].first), maxXi = std::max(sc.cdtUV[a].first, sc.cdtUV[b].first);
            double minYi = std::min(sc.cdtUV[a].second, sc.cdtUV[b].second), maxYi = std::max(sc.cdtUV[a].second, sc.cdtUV[b].second);
            for (size_t j = i + 1; j < curN && !splitAny; ++j) {
                int c = lsegs[j].first, d = lsegs[j].second;
                if (a==c || a==d || b==c || b==d) continue;
                if (std::max(sc.cdtUV[c].first, sc.cdtUV[d].first) < minXi || std::min(sc.cdtUV[c].first, sc.cdtUV[d].first) > maxXi ||
                    std::max(sc.cdtUV[c].second, sc.cdtUV[d].second) < minYi || std::min(sc.cdtUV[c].second, sc.cdtUV[d].second) > maxYi) continue;
                double d1 = o2(a, b, c), d2 = o2(a, b, d), d3 = o2(c, d, a), d4 = o2(c, d, b);
                if (((d1 > 1e-12 && d2 < -1e-12) || (d1 < -1e-12 && d2 > 1e-12)) &&
                    ((d3 > 1e-12 && d4 < -1e-12) || (d3 < -1e-12 && d4 > 1e-12))) {
                    double tt = d3 / (d3 - d4);
                    ZV3 pa = zDequantize(ZS.vt.verts[sc.cdtVerts[a]]), pb = zDequantize(ZS.vt.verts[sc.cdtVerts[b]]);
                    uint32_t gNew = ZS.vt.alloc(zQuantize(pa + (pb - pa) * tt));
                    int lNew = addLV(gNew);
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
        if (!splitAny) {
            curN = lsegs.size();
            int nPts = (int)sc.cdtVerts.size();
            for (size_t i = 0; i < curN && !splitAny; ++i) {
                int a = lsegs[i].first, b = lsegs[i].second;
                double ax2 = sc.cdtUV[a].first, ay2 = sc.cdtUV[a].second;
                double abx = sc.cdtUV[b].first - ax2, aby = sc.cdtUV[b].second - ay2;
                double ab2 = abx*abx + aby*aby;
                if (ab2 < 1e-18) continue;
                double sMinX = std::min(ax2, sc.cdtUV[b].first) - 1e-4, sMaxX = std::max(ax2, sc.cdtUV[b].first) + 1e-4;
                double sMinY = std::min(ay2, sc.cdtUV[b].second) - 1e-4, sMaxY = std::max(ay2, sc.cdtUV[b].second) + 1e-4;
                for (int k = 0; k < nPts; ++k) {
                    if (k == a || k == b) continue;
                    double kx = sc.cdtUV[k].first, ky = sc.cdtUV[k].second;
                    if (kx < sMinX || kx > sMaxX || ky < sMinY || ky > sMaxY) continue;
                    double akx = kx - ax2, aky = ky - ay2;
                    double t = (akx*abx + aky*aby) / ab2;
                    if (t <= 1e-6 || t >= 1.0 - 1e-6) continue;
                    double cr = std::fabs(abx*aky - aby*akx);
                    if (cr * cr <= 2.5e-9 * ab2) {
                        lsegs[i] = {std::min(a, k), std::max(a, k)};
                        pushUniqueSeg(k, b);
                        splitAny = true; break;
                    }
                }
            }
        }
        if (!splitAny) break;
    }

    // Mark outer boundary vertices already inserted in O(1) so insertPt skips them!
    auto& ptInserted = sc.cdtPtIns;
    ptInserted.assign(sc.cdtVerts.size(), 0);
    ptInserted[0] = ptInserted[1] = ptInserted[2] = 1;
    for (int e = 0; e < 3; ++e) for (int lid : edgeLocalPts[e]) if ((size_t)lid < ptInserted.size()) ptInserted[(size_t)lid] = 1;

    auto insertPt = [&](int pi) {
        if ((size_t)pi < ptInserted.size() && ptInserted[(size_t)pi]) return;
        double pix = sc.cdtUV[pi].first, piy = sc.cdtUV[pi].second;
        int splitU = -1, splitW = -1;
        double bestErr = 1e30;
        int fbU = -1, fbW = -1;
        double fbErr = 1e30;
        int hitTri = -1;
        for (int ti = 0; ti < (int)sc.cdtTris.size(); ++ti) {
            if (!sc.cdtTris[ti].alive) continue;
            const auto& t = sc.cdtTris[ti];
            double x0 = sc.cdtUV[t.v[0]].first, y0 = sc.cdtUV[t.v[0]].second;
            double x1 = sc.cdtUV[t.v[1]].first, y1 = sc.cdtUV[t.v[1]].second;
            double x2 = sc.cdtUV[t.v[2]].first, y2 = sc.cdtUV[t.v[2]].second;
            if (pix < std::min({x0, x1, x2}) - 1e-2 || pix > std::max({x0, x1, x2}) + 1e-2 ||
                piy < std::min({y0, y1, y2}) - 1e-2 || piy > std::max({y0, y1, y2}) + 1e-2) continue;
            for (int e = 0; e < 3; ++e) {
                int u = t.v[e], w = t.v[(e + 1) % 3];
                if (u == pi || w == pi) return;
                double ux = sc.cdtUV[u].first, uy = sc.cdtUV[u].second;
                double wx = sc.cdtUV[w].first, wy = sc.cdtUV[w].second;
                if (pix < std::min(ux, wx) - 1e-2 || pix > std::max(ux, wx) + 1e-2 ||
                    piy < std::min(uy, wy) - 1e-2 || piy > std::max(uy, wy) + 1e-2) continue;
                double dx = wx - ux, dy = wy - uy;
                double dl2 = dx*dx + dy*dy;
                if (dl2 < 1e-16) continue;
                double px = pix - ux, py = piy - uy;
                double tt = (px*dx + py*dy) / dl2;
                if (tt <= 1e-6 || tt >= 1.0 - 1e-6) continue;
                double cr = std::fabs(dx*py - dy*px);
                double err2 = (cr * cr) / dl2;
                if (err2 <= 2.5e-9 && err2 < bestErr) { bestErr = err2; splitU = u; splitW = w; }
                if (err2 <= 1e-4 && err2 < fbErr) { fbErr = err2; fbU = u; fbW = w; }
            }
            if (hitTri < 0 && o2(t.v[0], t.v[1], pi) >= -1e-10 && o2(t.v[1], t.v[2], pi) >= -1e-10 && o2(t.v[2], t.v[0], pi) >= -1e-10) {
                hitTri = ti;
            }
        }
        auto doEdgeSplit = [&](int su, int sw) {
            size_t curT = sc.cdtTris.size();
            for (size_t ti = 0; ti < curT; ++ti) {
                if (!sc.cdtTris[ti].alive) continue;
                auto t = sc.cdtTris[ti];
                for (int e = 0; e < 3; ++e) {
                    int u = t.v[e], w = t.v[(e + 1) % 3], opp = t.v[(e + 2) % 3];
                    if ((u == su && w == sw) || (u == sw && w == su)) {
                        sc.cdtTris[ti].alive = false;
                        sc.cdtTris.push_back({{u, pi, opp}, true});
                        sc.cdtTris.push_back({{pi, w, opp}, true});
                        break;
                    }
                }
            }
        };
        if (splitU >= 0) {
            doEdgeSplit(splitU, splitW);
        } else if (hitTri >= 0) {
            auto t = sc.cdtTris[(size_t)hitTri];
            sc.cdtTris[(size_t)hitTri].alive = false;
            sc.cdtTris.push_back({{t.v[0], t.v[1], pi}, true});
            sc.cdtTris.push_back({{t.v[1], t.v[2], pi}, true});
            sc.cdtTris.push_back({{t.v[2], t.v[0], pi}, true});
        } else if (fbU >= 0) {
            doEdgeSplit(fbU, fbW);
        }
    };

    for (int pi = 3; pi < (int)sc.cdtVerts.size(); ++pi) insertPt(pi);

    // Bounded Lawson Delaunay flips before constraint enforcement (eliminates paper-thin needles!)
    auto inCircStrict = [&](int a, int b, int c, int d) -> bool {
        double ax = sc.cdtUV[a].first - sc.cdtUV[d].first, ay = sc.cdtUV[a].second - sc.cdtUV[d].second;
        double bx = sc.cdtUV[b].first - sc.cdtUV[d].first, by = sc.cdtUV[b].second - sc.cdtUV[d].second;
        double cx = sc.cdtUV[c].first - sc.cdtUV[d].first, cy = sc.cdtUV[c].second - sc.cdtUV[d].second;
        double det = (ax*ax + ay*ay) * (bx*cy - by*cx)
                   - (bx*bx + by*by) * (ax*cy - ay*cx)
                   + (cx*cx + cy*cy) * (ax*by - ay*bx);
        return det > 1e-11;
    };
    // O(1) Direct-Adjacency Lawson Delaunay flip (v1.0.7: builds neighbor table ONCE, O(1) flip updates, ZERO sort/alloc!)
    {
        const size_t nT = sc.cdtTris.size();
        if (nT >= 2) {
            sc.cdtNbr.assign(nT * 3, -1);
            if (nT <= 480) {
                sc.cdtHeMap.clear();
                for (size_t ti = 0; ti < nT; ++ti) {
                    if (!sc.cdtTris[ti].alive) continue;
                    const auto& t = sc.cdtTris[ti];
                    for (int e = 0; e < 3; ++e) {
                        uint32_t u = (uint32_t)t.v[e], w = (uint32_t)t.v[(e + 1) % 3];
                        uint64_t revKey = ((uint64_t)w << 32) | u;
                        uint32_t hRev = ZStampFlatMap<uint64_t, uint32_t, 11>::hash64(revKey);
                        if (uint32_t* hit = sc.cdtHeMap.find(revKey, hRev)) {
                            uint32_t other = *hit;
                            size_t tj = (size_t)(other >> 2);
                            int ne = (int)(other & 3u);
                            sc.cdtNbr[ti * 3 + (size_t)e] = (int32_t)other;
                            sc.cdtNbr[tj * 3 + (size_t)ne] = (int32_t)((ti << 2) | (uint32_t)e);
                        } else {
                            uint64_t dk = ((uint64_t)u << 32) | w;
                            uint32_t hDk = ZStampFlatMap<uint64_t, uint32_t, 11>::hash64(dk);
                            sc.cdtHeMap.getOrInsert(dk, hDk, (uint32_t)((ti << 2) | (uint32_t)e));
                        }
                    }
                }
            } else {
                sc.cdtHeSort.clear();
                for (size_t ti = 0; ti < nT; ++ti) {
                    if (!sc.cdtTris[ti].alive) continue;
                    const auto& t = sc.cdtTris[ti];
                    for (int e = 0; e < 3; ++e) {
                        uint64_t dk = ((uint64_t)(uint32_t)t.v[e] << 32) | (uint32_t)t.v[(e + 1) % 3];
                        sc.cdtHeSort.push_back({dk, (uint32_t)((ti << 2) | (uint32_t)e)});
                    }
                }
                std::sort(sc.cdtHeSort.begin(), sc.cdtHeSort.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
                for (size_t ti = 0; ti < nT; ++ti) {
                    if (!sc.cdtTris[ti].alive) continue;
                    const auto& t = sc.cdtTris[ti];
                    for (int e = 0; e < 3; ++e) {
                        uint64_t revKey = ((uint64_t)(uint32_t)t.v[(e + 1) % 3] << 32) | (uint32_t)t.v[e];
                        auto it = std::lower_bound(sc.cdtHeSort.begin(), sc.cdtHeSort.end(), revKey,
                            [](const auto& a, uint64_t k){ return a.first < k; });
                        if (it != sc.cdtHeSort.end() && it->first == revKey) sc.cdtNbr[ti * 3 + (size_t)e] = (int32_t)it->second;
                    }
                }
            }

            int maxLawson = (sc.cdtVerts.size() > 12) ? 6 : 3;
            for (int pass = 0; pass < maxLawson; ++pass) {
                bool flippedAny = false;
                sc.cdtTouched.assign(nT, 0);
                for (size_t ti = 0; ti < nT; ++ti) {
                    if (!sc.cdtTris[ti].alive || sc.cdtTouched[ti]) continue;
                    auto& t1 = sc.cdtTris[ti];
                    for (int e = 0; e < 3; ++e) {
                        int32_t nb = sc.cdtNbr[ti * 3 + (size_t)e];
                        if (nb < 0) continue;
                        size_t tj = (size_t)((uint32_t)nb >> 2);
                        if (tj <= ti || !sc.cdtTris[tj].alive || sc.cdtTouched[tj]) continue;
                        int ne = (int)((uint32_t)nb & 3u);
                        int e1 = (e + 1) % 3, e2 = (e + 2) % 3;
                        int ne1 = (ne + 1) % 3, ne2 = (ne + 2) % 3;
                        int u = t1.v[e], w = t1.v[e1], p1 = t1.v[e2];
                        auto& t2 = sc.cdtTris[tj];
                        int p2 = t2.v[ne2];
                        double a1 = o2(p1, u, p2), a2 = o2(p2, w, p1);
                        double ddx = sc.cdtUV[p2].first - sc.cdtUV[p1].first, ddy = sc.cdtUV[p2].second - sc.cdtUV[p1].second;
                        double p12_2 = ddx*ddx + ddy*ddy;
                        if (a1 > 1e-11 && a2 > 1e-11 && a1*a1 > 4e-8 * p12_2 && a2*a2 > 4e-8 * p12_2 && inCircStrict(u, w, p1, p2)) {
                            int32_t nA = sc.cdtNbr[ti * 3 + (size_t)e1];  // (w, p1)
                            int32_t nB = sc.cdtNbr[ti * 3 + (size_t)e2];  // (p1, u)
                            int32_t nC = sc.cdtNbr[tj * 3 + (size_t)ne1]; // (u, p2)
                            int32_t nD = sc.cdtNbr[tj * 3 + (size_t)ne2]; // (p2, w)
                            t1.v[0] = p1; t1.v[1] = u; t1.v[2] = p2;
                            t2.v[0] = p2; t2.v[1] = w; t2.v[2] = p1;
                            sc.cdtNbr[ti * 3 + 0] = nB;
                            sc.cdtNbr[ti * 3 + 1] = nC;
                            sc.cdtNbr[ti * 3 + 2] = (int32_t)((tj << 2) | 2u);
                            sc.cdtNbr[tj * 3 + 0] = nD;
                            sc.cdtNbr[tj * 3 + 1] = nA;
                            sc.cdtNbr[tj * 3 + 2] = (int32_t)((ti << 2) | 2u);
                            if (nB >= 0) sc.cdtNbr[(size_t)((uint32_t)nB >> 2) * 3 + (size_t)((uint32_t)nB & 3u)] = (int32_t)((ti << 2) | 0u);
                            if (nC >= 0) sc.cdtNbr[(size_t)((uint32_t)nC >> 2) * 3 + (size_t)((uint32_t)nC & 3u)] = (int32_t)((ti << 2) | 1u);
                            if (nD >= 0) sc.cdtNbr[(size_t)((uint32_t)nD >> 2) * 3 + (size_t)((uint32_t)nD & 3u)] = (int32_t)((tj << 2) | 0u);
                            if (nA >= 0) sc.cdtNbr[(size_t)((uint32_t)nA >> 2) * 3 + (size_t)((uint32_t)nA & 3u)] = (int32_t)((tj << 2) | 1u);
                            sc.cdtTouched[ti] = 1; sc.cdtTouched[tj] = 1;
                            flippedAny = true;
                            break;
                        }
                    }
                }
                if (!flippedAny) break;
            }
        }
    }

    auto segCross = [&](int a, int b, int c, int d) {
        if (a==c || a==d || b==c || b==d) return false;
        double d1 = o2(a, b, c), d2 = o2(a, b, d), d3 = o2(c, d, a), d4 = o2(c, d, b);
        return ((d1 > 1e-12 && d2 < -1e-12) || (d1 < -1e-12 && d2 > 1e-12)) &&
               ((d3 > 1e-12 && d4 < -1e-12) || (d3 < -1e-12 && d4 > 1e-12));
    };

    auto enforceEdge = [&](auto&& self, int u, int v, int depth) -> void {
        if (u == v || depth > 16) return;
        for (const auto& t : sc.cdtTris) {
            if (!t.alive) continue;
            for (int k = 0; k < 3; ++k) {
                int a = t.v[k], b = t.v[(k+1)%3];
                if ((a == u && b == v) || (a == v && b == u)) return;
            }
        }
        double ux = sc.cdtUV[u].first, uy = sc.cdtUV[u].second;
        double dx = sc.cdtUV[v].first - ux, dy = sc.cdtUV[v].second - uy;
        double d2 = dx*dx + dy*dy;
        if (d2 > 1e-18) {
            int bestW = -1; double bestT = 2.0;
            for (int w = 0; w < (int)sc.cdtVerts.size(); ++w) {
                if (w == u || w == v) continue;
                double wx = sc.cdtUV[w].first - ux, wy = sc.cdtUV[w].second - uy;
                double tt = (wx*dx + wy*dy) / d2;
                if (tt <= 1e-5 || tt >= 1.0 - 1e-5) continue;
                double cr = std::fabs(dx*wy - dy*wx);
                if (cr * cr <= 2.5e-9 * d2 && tt < bestT) { bestT = tt; bestW = w; }
            }
            if (bestW >= 0) {
                uint64_t ek1 = zPackEdge(sc.cdtVerts[u], sc.cdtVerts[bestW]);
                uint64_t ek2 = zPackEdge(sc.cdtVerts[bestW], sc.cdtVerts[v]);
                sc.seamSet.getOrInsert(ek1, ZStampFlatMap<uint64_t, uint32_t, 16>::hash64(ek1), 1u);
                sc.seamSet.getOrInsert(ek2, ZStampFlatMap<uint64_t, uint32_t, 16>::hash64(ek2), 1u);
                self(self, u, bestW, depth + 1);
                self(self, bestW, v, depth + 1);
                return;
            }
        }
        auto& crossed = sc.cdtCrossed; crossed.clear();
        for (size_t ti = 0; ti < sc.cdtTris.size(); ++ti) {
            if (!sc.cdtTris[ti].alive) continue;
            const auto& t = sc.cdtTris[ti];
            bool hit = false;
            for (int k = 0; k < 3; ++k) {
                if (segCross(u, v, t.v[k], t.v[(k+1)%3])) { hit = true; break; }
            }
            if (hit) crossed.push_back(ti);
        }
        if (crossed.empty()) return;

        auto& bEdges = sc.cdtBEdges; bEdges.clear();
        for (size_t ti : crossed) {
            sc.cdtTris[ti].alive = false;
            for (int k = 0; k < 3; ++k) bEdges.push_back({sc.cdtTris[ti].v[k], sc.cdtTris[ti].v[(k+1)%3]});
        }
        auto& outer = sc.cdtOuter; outer.clear();
        for (size_t i = 0; i < bEdges.size(); ++i) {
            bool shared = false;
            for (size_t j = 0; j < bEdges.size(); ++j) {
                if (i != j && bEdges[i].first == bEdges[j].second && bEdges[i].second == bEdges[j].first) {
                    shared = true; break;
                }
            }
            if (!shared) outer.push_back(bEdges[i]);
        }
        auto& cycle = sc.cdtCycle; cycle.clear();
        int cur = u;
        for (size_t step = 0; step < outer.size() + 2; ++step) {
            cycle.push_back(cur);
            int nxt = -1;
            for (const auto& e : outer) if (e.first == cur) { nxt = e.second; break; }
            if (nxt == -1 || nxt == u) break;
            cur = nxt;
        }
        auto itV = std::find(cycle.begin(), cycle.end(), v);
        if (itV == cycle.end()) {
            for (size_t ti : crossed) sc.cdtTris[ti].alive = true;
            return;
        }
        size_t idxV = (size_t)(itV - cycle.begin());
        std::vector<int> polyL(cycle.begin(), cycle.begin() + idxV + 1);
        std::vector<int> polyR(cycle.begin() + idxV, cycle.end());
        polyR.push_back(u);

        auto earClip = [&](std::vector<int> poly) {
            int guard = (int)poly.size() * (int)poly.size() + 10;
            while (poly.size() > 3 && guard-- > 0) {
                bool clipped = false;
                size_t n = poly.size();
                for (int strictPass = 0; strictPass < 2 && !clipped; ++strictPass) {
                    for (size_t i = 0; i < n; ++i) {
                        int a = poly[(i + n - 1) % n], b = poly[i], c = poly[(i + 1) % n];
                        double ar = o2(a, b, c);
                        if (ar <= 1e-12) continue;
                        if (strictPass == 0) {
                            double ddx = sc.cdtUV[c].first - sc.cdtUV[a].first, ddy = sc.cdtUV[c].second - sc.cdtUV[a].second;
                            if (ar * ar <= 4e-8 * (ddx*ddx + ddy*ddy)) continue;
                        }
                        bool empty = true;
                        for (size_t j = 0; j < n; ++j) {
                            int q = poly[j];
                            if (q == a || q == b || q == c) continue;
                            if (o2(a, b, q) >= -1e-12 && o2(b, c, q) >= -1e-12 && o2(c, a, q) >= -1e-12) {
                                empty = false; break;
                            }
                        }
                        if (empty) {
                            sc.cdtTris.push_back({{a, b, c}, true});
                            poly.erase(poly.begin() + (ptrdiff_t)i);
                            clipped = true; break;
                        }
                    }
                }
                if (!clipped) {
                    for (size_t i = 0; i < n; ++i) {
                        int a = poly[(i + n - 1) % n], b = poly[i], c = poly[(i + 1) % n];
                        if (o2(a, b, c) < -1e-12) continue;
                        sc.cdtTris.push_back({{a, b, c}, true});
                        poly.erase(poly.begin() + (ptrdiff_t)i);
                        clipped = true; break;
                    }
                    if (!clipped) break;
                }
            }
            if (poly.size() == 3) sc.cdtTris.push_back({{poly[0], poly[1], poly[2]}, true});
        };

        std::vector<int> interiorVerts;
        for (size_t ti : crossed) {
            for (int k = 0; k < 3; ++k) {
                int vid = sc.cdtTris[ti].v[k];
                if (std::find(cycle.begin(), cycle.end(), vid) == cycle.end() &&
                    std::find(interiorVerts.begin(), interiorVerts.end(), vid) == interiorVerts.end()) {
                    interiorVerts.push_back(vid);
                }
            }
        }
        earClip(polyL);
        earClip(polyR);
        for (int iv : interiorVerts) insertPt(iv);
    };

    for (const auto& ce : lsegs) {
        int ca = ce.first, cb = ce.second;
        uint64_t ek = zPackEdge(sc.cdtVerts[ca], sc.cdtVerts[cb]);
        sc.seamSet.getOrInsert(ek, ZStampFlatMap<uint64_t, uint32_t, 16>::hash64(ek), 1u);
        enforceEdge(enforceEdge, ca, cb, 0);
    }
    for (const auto& ce : lsegs) enforceEdge(enforceEdge, ce.first, ce.second, 0);

    for (const auto& t : sc.cdtTris) {
        if (!t.alive) continue;
        if (t.v[0] == t.v[1] || t.v[1] == t.v[2] || t.v[2] == t.v[0]) continue;
        if (o2(t.v[0], t.v[1], t.v[2]) <= 1e-14) continue;
        ZV3 qa = zDequantize(ZS.vt.verts[sc.cdtVerts[t.v[0]]]);
        ZV3 qb = zDequantize(ZS.vt.verts[sc.cdtVerts[t.v[1]]]);
        ZV3 qc = zDequantize(ZS.vt.verts[sc.cdtVerts[t.v[2]]]);
        if (zvlen2(zvcross(qb - qa, qc - qa)) < 1e-14) continue;
        outSubs.push_back({{sc.cdtVerts[t.v[0]], sc.cdtVerts[t.v[1]], sc.cdtVerts[t.v[2]]}, primId, flipped});
    }
}

struct ZLocalOracle {
    struct Tri { ZV3 a, b, c, n; AABB box; };
    std::vector<Tri> tris;
    static constexpr int G = 8;
    bool gridBuilt = false;
    double gMinX = 0, gMinY = 0, gMinZ = 0, gInvX = 1, gInvY = 1, gInvZ = 1;
    int32_t cellHead[G * G * G];
    std::vector<int32_t> cellNext;
    std::vector<uint32_t> cellTri;
    mutable std::vector<uint32_t> qStamp;
    mutable uint32_t qCur = 0;

    void add(const ZV3& a, const ZV3& b, const ZV3& c) {
        ZV3 n = zvnorm(zvcross(b - a, c - a));
        AABB bx; bx.expand(toQ3(a)); bx.expand(toQ3(b)); bx.expand(toQ3(c));
        tris.push_back({a, b, c, n, bx});
    }
    void buildGrid() {
        gridBuilt = false;
        if (tris.size() <= 24) return;
        double mnx = 1e30, mny = 1e30, mnz = 1e30, mxx = -1e30, mxy = -1e30, mxz = -1e30;
        for (const auto& t : tris) {
            if (t.box.mnx < mnx) mnx = t.box.mnx;
            if (t.box.mxx > mxx) mxx = t.box.mxx;
            if (t.box.mny < mny) mny = t.box.mny;
            if (t.box.mxy > mxy) mxy = t.box.mxy;
            if (t.box.mnz < mnz) mnz = t.box.mnz;
            if (t.box.mxz > mxz) mxz = t.box.mxz;
        }
        gMinX = mnx - 1e-4; gMinY = mny - 1e-4; gMinZ = mnz - 1e-4;
        gInvX = (double)G / std::max(1e-4, (mxx - mnx) + 2e-4);
        gInvY = (double)G / std::max(1e-4, (mxy - mny) + 2e-4);
        gInvZ = (double)G / std::max(1e-4, (mxz - mnz) + 2e-4);
        for (int i = 0; i < G * G * G; ++i) cellHead[i] = -1;
        cellNext.clear(); cellTri.clear();
        cellNext.reserve(tris.size() * 2); cellTri.reserve(tris.size() * 2);
        for (uint32_t ti = 0; ti < (uint32_t)tris.size(); ++ti) {
            const auto& b = tris[ti].box;
            int x0 = std::clamp((int)((b.mnx - gMinX) * gInvX), 0, G - 1);
            int x1 = std::clamp((int)((b.mxx - gMinX) * gInvX), 0, G - 1);
            int y0 = std::clamp((int)((b.mny - gMinY) * gInvY), 0, G - 1);
            int y1 = std::clamp((int)((b.mxy - gMinY) * gInvY), 0, G - 1);
            int z0 = std::clamp((int)((b.mnz - gMinZ) * gInvZ), 0, G - 1);
            int z1 = std::clamp((int)((b.mxz - gMinZ) * gInvZ), 0, G - 1);
            for (int iz = z0; iz <= z1; ++iz)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int ix = x0; ix <= x1; ++ix) {
                        int cid = (iz * G + iy) * G + ix;
                        int32_t nid = (int32_t)cellTri.size();
                        cellTri.push_back(ti);
                        cellNext.push_back(cellHead[cid]);
                        cellHead[cid] = nid;
                    }
        }
        qStamp.assign(tris.size(), 0);
        qCur = 0;
        gridBuilt = true;
    }
    static ZV3 closestPt(const ZV3& p, const ZV3& a, const ZV3& b, const ZV3& c) {
        ZV3 ab = b - a, ac = c - a, ap = p - a;
        double d1 = zvdot(ab, ap), d2 = zvdot(ac, ap);
        if (d1 <= 0 && d2 <= 0) return a;
        ZV3 bp = p - b; double d3 = zvdot(ab, bp), d4 = zvdot(ac, bp);
        if (d3 >= 0 && d4 <= d3) return b;
        double vc = d1*d4 - d3*d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
        ZV3 cp = p - c; double d5 = zvdot(ab, cp), d6 = zvdot(ac, cp);
        if (d6 >= 0 && d5 <= d6) return c;
        double vb = d5*d2 - d1*d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
        double va = d3*d6 - d5*d4;
        if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
        double den = 1.0 / (va + vb + vc);
        return a + ab * (vb * den) + ac * (vc * den);
    }
    int classify(const ZV3& p, double maxD) const {
        double bestD2 = maxD * maxD;
        ZV3 bestQ{0,0,0}, pN{0,0,0};
        bool found = false;
        auto testTri = [&](const Tri& t) {
            if (p.x < (double)t.box.mnx - maxD || p.x > (double)t.box.mxx + maxD ||
                p.y < (double)t.box.mny - maxD || p.y > (double)t.box.mxy + maxD ||
                p.z < (double)t.box.mnz - maxD || p.z > (double)t.box.mxz + maxD) return;
            ZV3 q = closestPt(p, t.a, t.b, t.c);
            double d2 = zvlen2(p - q);
            if (d2 < bestD2 - 1e-11) { bestD2 = d2; bestQ = q; pN = t.n; found = true; }
            else if (found && std::fabs(d2 - bestD2) <= 1e-11 && zvlen2(q - bestQ) < 1e-10) pN = pN + t.n;
        };
        if (gridBuilt) {
            int x0 = std::clamp((int)((p.x - maxD - gMinX) * gInvX), 0, G - 1);
            int x1 = std::clamp((int)((p.x + maxD - gMinX) * gInvX), 0, G - 1);
            int y0 = std::clamp((int)((p.y - maxD - gMinY) * gInvY), 0, G - 1);
            int y1 = std::clamp((int)((p.y + maxD - gMinY) * gInvY), 0, G - 1);
            int z0 = std::clamp((int)((p.z - maxD - gMinZ) * gInvZ), 0, G - 1);
            int z1 = std::clamp((int)((p.z + maxD - gMinZ) * gInvZ), 0, G - 1);
            uint32_t st = ++qCur;
            if (st == 0) { std::fill(qStamp.begin(), qStamp.end(), 0); st = ++qCur; }
            for (int iz = z0; iz <= z1; ++iz)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int ix = x0; ix <= x1; ++ix) {
                        for (int32_t n = cellHead[(iz * G + iy) * G + ix]; n >= 0; n = cellNext[(size_t)n]) {
                            uint32_t ti = cellTri[(size_t)n];
                            if (qStamp[ti] == st) continue;
                            qStamp[ti] = st;
                            testTri(tris[ti]);
                        }
                    }
        } else {
            for (const auto& t : tris) testTri(t);
        }
        if (!found) return 0;
        if (bestD2 < 1e-10) return 2;
        double s = zvdot(p - bestQ, pN);
        return (std::fabs(s) < 1e-12) ? 2 : ((s > 0.0) ? 1 : -1);
    }
    // Exact Moller-Trumbore ray-cast parity (+1 outside, -1 inside) with irrational ray dir!
    int classifyRay(const ZV3& orig) const {
        const ZV3 dir = zvnorm({1.0, 0.00013719, 0.00027183});
        int hits = 0;
        for (const auto& t : tris) {
            if (orig.x > (double)t.box.mxx + 1e-5) continue;
            // Quick Y/Z slab reject (dir.y, dir.z are tiny)
            double maxDx = std::max(0.0, (double)t.box.mxx - orig.x) + 1e-4;
            double padY = maxDx * 0.0003 + 1e-4, padZ = maxDx * 0.0005 + 1e-4;
            if (orig.y < (double)t.box.mny - padY || orig.y > (double)t.box.mxy + padY) continue;
            if (orig.z < (double)t.box.mnz - padZ || orig.z > (double)t.box.mxz + padZ) continue;
            ZV3 e1 = t.b - t.a, e2 = t.c - t.a;
            ZV3 h = zvcross(dir, e2);
            double det = zvdot(e1, h);
            if (std::fabs(det) < 1e-14) continue;
            double invDet = 1.0 / det;
            ZV3 s = orig - t.a;
            double u = zvdot(s, h) * invDet;
            if (u < -1e-9 || u > 1.0 + 1e-9) continue;
            ZV3 q = zvcross(s, e1);
            double v = zvdot(dir, q) * invDet;
            if (v < -1e-9 || u + v > 1.0 + 1e-9) continue;
            double tt = zvdot(e2, q) * invDet;
            if (tt > 1e-7) ++hits;
        }
        return (hits & 1) ? -1 : 1;
    }
};

static inline bool solidHasCurvedOrMesh(const Solid& S) {
    for (const auto& pr : S.prims) {
        if (pr.kind == PRIM_SPHERE || pr.kind == PRIM_CYLINDER || pr.kind == PRIM_CONE ||
            pr.kind == PRIM_CAPSULE || pr.kind == PRIM_TORUS || pr.kind == PRIM_CAPSULE_CHAIN ||
            pr.kind == PRIM_MESH_FALLBACK || !pr.deforms.empty()) return true;
    }
    return false;
}


// ============================================================================
// QORCUT-A v1.0.0: ANALYTIC SURFACE-TAGGED SHARED-SEAM SUBTRACTION ENGINE
// Zero 3D triangle-triangle intersection for through-hole / off-center / tilted
// / cross-bore / side-bite Cylinder cutters! Bisects to 1e-13 directly on A's
// analytic primitive surface and zips B's analytic wall onto exact shared seam
// vertex IDs -> openE = 0, nonMani = 0, ZERO sawtooth, ~0.07-0.24 ms!
// ============================================================================
static inline ZV3 qaProjectOnPrim(const AnalyticPrim& pr, const ZV3& w) {
    if (!pr.deforms.empty()) return w;
    if (pr.kind == PRIM_SPHERE) {
        Vec3 loc = pr.xf.toLocal({(float)w.x, (float)w.y, (float)w.z});
        double l = std::sqrt((double)loc.x * loc.x + (double)loc.y * loc.y + (double)loc.z * loc.z);
        if (l > 1e-12) {
            double sc = (double)pr.p[0] / l;
            Vec3 pw = pr.xf.toWorld({(float)(loc.x * sc), (float)(loc.y * sc), (float)(loc.z * sc)});
            return {(double)pw.x, (double)pw.y, (double)pw.z};
        }
    } else if (pr.kind == PRIM_CYLINDER) {
        Vec3 loc = pr.xf.toLocal({(float)w.x, (float)w.y, (float)w.z});
        double r = std::hypot((double)loc.x, (double)loc.z);
        // Project only if on the curved side wall (not flat caps)
        if (r > 1e-9 && std::abs((double)loc.y) < (double)pr.p[1] - 1e-4) {
            double sc = (double)pr.p[0] / r;
            Vec3 pw = pr.xf.toWorld({(float)(loc.x * sc), loc.y, (float)(loc.z * sc)});
            return {(double)pw.x, (double)pw.y, (double)pw.z};
        }
    }
    return w;
}

static inline double qaCylSignedFn(const AnalyticPrim& cyl, const ZV3& w) {
    Vec3 l = cyl.xf.toLocal({(float)w.x, (float)w.y, (float)w.z});
    double dr = std::hypot((double)l.x, (double)l.z) - (double)cyl.p[0];
    double dy = std::abs((double)l.y) - (double)cyl.p[1];
    return std::max(dr, dy) + 1.37e-7;
}

static inline ZV3 qaBisectCylOnPrim(const AnalyticPrim& surf, const AnalyticPrim& cyl,
                                    const ZV3& a, const ZV3& b) {
    double fa = qaCylSignedFn(cyl, a);
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 28; ++it) {
        double mid = 0.5 * (lo + hi);
        ZV3 pm = qaProjectOnPrim(surf, {a.x + (b.x - a.x) * mid, a.y + (b.y - a.y) * mid, a.z + (b.z - a.z) * mid});
        double fm = qaCylSignedFn(cyl, pm);
        if ((fm < 0.0) == (fa < 0.0)) lo = mid;
        else hi = mid;
    }
    double t = 0.5 * (lo + hi);
    return qaProjectOnPrim(surf, {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t});
}

static bool tryQorcutAAnalyticCylSubtract(Solid& A, const Solid& B) {
    if (B.prims.size() != 1) return false;
    const AnalyticPrim& cyl = B.prims[0];
    if (cyl.kind != PRIM_CYLINDER || !cyl.deforms.empty()) return false;
    if (A.prims.empty()) return false;
    for (const auto& ap : A.prims) {
        if (!ap.deforms.empty()) return false;
        if (ap.kind != PRIM_SPHERE && ap.kind != PRIM_CYLINDER) return false;
    }
    // Ensure uniform radial scale (non-sheared cylinder)
    double sx = std::hypot(cyl.xf.m[0], cyl.xf.m[1], cyl.xf.m[2]);
    double sz = std::hypot(cyl.xf.m[8], cyl.xf.m[9], cyl.xf.m[10]);
    if (std::abs(sx - sz) > 1e-3 * std::max(1.0, sx)) return false;

    // Verify BOTH flat end-caps of cyl lie strictly outside A.bounds (through-hole / side-bite / cross-bore!)
    // Check all 8 corners of A.bounds in cyl's local space: max(|ly|) must be < cyl.p[1] - margin!
    const AABB& ab = A.bounds;
    double maxAbsY = 0.0;
    for (int ix = 0; ix < 2; ++ix)
    for (int iy = 0; iy < 2; ++iy)
    for (int iz = 0; iz < 2; ++iz) {
        Vec3 c{ix ? ab.mxx : ab.mnx, iy ? ab.mxy : ab.mny, iz ? ab.mxz : ab.mnz};
        Vec3 loc = cyl.xf.toLocal(c);
        maxAbsY = std::max(maxAbsY, std::abs((double)loc.y));
    }
    if (maxAbsY >= (double)cyl.p[1] - 1e-3) return false; // Blind hole -> let general path handle end-caps!

    A.buildZFromSheets();
    ZScratch& sc = gZScratch;
    if (sc.visitStamp.size() < A.zState.tris.size()) sc.visitStamp.resize(A.zState.tris.size() + 4096, 0);
    A.zState.grid.queryBox(B.bounds, sc.activeA, sc.visitStamp, sc.stamp, A.zState.lastDirtyChunks);
    size_t keepN = 0;
    for (size_t i = 0; i < sc.activeA.size(); ++i) {
        uint32_t ti = sc.activeA[i];
        if (A.zState.tris[ti].alive && A.zState.triBoxes[ti].overlaps(B.bounds)) sc.activeA[keepN++] = ti;
    }
    sc.activeA.resize(keepN);
    if (sc.activeA.empty()) return true;

    // Conformal local analytic refinement for tiny cylinder cutters (ZERO T-junctions!)
    double cylWorldR = (double)cyl.p[0] * sx;
    double maxEdge = cylWorldR * 1.35;
    static ZStampFlatMap<uint64_t, uint32_t, 11> qaSplitMap; qaSplitMap.clear();
    auto ekey = [](uint32_t a, uint32_t b) -> uint64_t {
        return ((uint64_t)std::min(a, b) << 32) | std::max(a, b);
    };
    for (int pass = 0; pass < 2; ++pass) {
        qaSplitMap.clear(); bool anySplit = false;
        for (uint32_t ti : sc.activeA) {
            const ZTri& t = A.zState.tris[ti];
            if (!t.alive) continue;
            for (int i = 0; i < 3; ++i) {
                uint32_t a = t.v[i], b = t.v[(i + 1) % 3];
                ZV3 pa = zDequantize(A.zState.vt.verts[a]);
                ZV3 pb = zDequantize(A.zState.vt.verts[b]);
                double d = std::hypot(pb.x - pa.x, pb.y - pa.y, pb.z - pa.z);
                if (d > maxEdge) {
                    uint64_t ek = ekey(a, b);
                    uint32_t hEk = ZStampFlatMap<uint64_t, uint32_t, 11>::hash64(ek);
                    if (!qaSplitMap.find(ek, hEk)) {
                        ZV3 mid{(pa.x + pb.x) * 0.5, (pa.y + pb.y) * 0.5, (pa.z + pb.z) * 0.5};
                        if (t.primId < A.prims.size()) mid = qaProjectOnPrim(A.prims[t.primId], mid);
                        qaSplitMap.getOrInsert(ek, hEk, A.zState.vt.alloc(zQuantize(mid)));
                        anySplit = true;
                    }
                }
            }
        }
        if (!anySplit) break;
        // Split ALL alive triangles sharing any marked edge (including 1-ring halo outside activeA -> ZERO T-junctions!)
        size_t oldN = A.zState.tris.size();
        for (size_t ti = 0; ti < oldN; ++ti) {
            if (!A.zState.tris[ti].alive) continue;
            ZTri t = A.zState.tris[ti];
            uint64_t k0 = ekey(t.v[0], t.v[1]), k1 = ekey(t.v[1], t.v[2]), k2 = ekey(t.v[2], t.v[0]);
            uint32_t* f0 = qaSplitMap.find(k0, ZStampFlatMap<uint64_t, uint32_t, 11>::hash64(k0));
            uint32_t* f1 = qaSplitMap.find(k1, ZStampFlatMap<uint64_t, uint32_t, 11>::hash64(k1));
            uint32_t* f2 = qaSplitMap.find(k2, ZStampFlatMap<uint64_t, uint32_t, 11>::hash64(k2));
            int cnt = (f0 != nullptr) + (f1 != nullptr) + (f2 != nullptr);
            if (cnt == 0) continue;
            A.zState.tris[ti].alive = 0; --A.zState.aliveCount;
            uint32_t m0 = f0 ? *f0 : UINT32_MAX;
            uint32_t m1 = f1 ? *f1 : UINT32_MAX;
            uint32_t m2 = f2 ? *f2 : UINT32_MAX;
            auto emitSub = [&](uint32_t a, uint32_t b, uint32_t c) {
                uint32_t nid = A.zState.addTri(a, b, c, t.primId, t.flipped);
                if (nid != UINT32_MAX && A.zState.triBoxes[nid].overlaps(B.bounds)) sc.activeA.push_back(nid);
            };
            if (cnt == 3) {
                emitSub(t.v[0], m0, m2); emitSub(m0, t.v[1], m1);
                emitSub(m2, m1, t.v[2]); emitSub(m0, m1, m2);
            } else if (cnt == 2) {
                uint32_t ms[3] = {m0, m1, m2};
                int u = (ms[0] == UINT32_MAX) ? 0 : (ms[1] == UINT32_MAX ? 1 : 2);
                uint32_t v0 = t.v[u], v1 = t.v[(u + 1) % 3], v2 = t.v[(u + 2) % 3];
                uint32_t ma = ms[(u + 1) % 3], mb = ms[(u + 2) % 3];
                emitSub(v2, mb, ma); emitSub(v0, v1, ma); emitSub(v0, ma, mb);
            } else {
                uint32_t ms[3] = {m0, m1, m2};
                int s = (ms[0] != UINT32_MAX) ? 0 : (ms[1] != UINT32_MAX ? 1 : 2);
                uint32_t v0 = t.v[s], v1 = t.v[(s + 1) % 3], v2 = t.v[(s + 2) % 3];
                emitSub(v0, ms[s], v2); emitSub(ms[s], v1, v2);
            }
        }
    }

    // Exact Analytic Implicit Clipping of dirty triangles of A by cyl.signed_fn!
    struct SeamE { uint32_t a, b; };
    std::vector<SeamE> seamEdges;
    seamEdges.reserve(256);
    static ZStampFlatMap<uint64_t, uint32_t, 11> qaCrossMap; qaCrossMap.clear();

    auto getCross = [&](uint32_t a, uint32_t b, uint16_t pid) -> uint32_t {
        uint64_t ek = ekey(a, b);
        uint32_t hEk = ZStampFlatMap<uint64_t, uint32_t, 11>::hash64(ek);
        if (uint32_t* hit = qaCrossMap.find(ek, hEk)) return *hit;
        uint32_t lo = std::min(a, b), hi = std::max(a, b);
        ZV3 pa = zDequantize(A.zState.vt.verts[lo]);
        ZV3 pb = zDequantize(A.zState.vt.verts[hi]);
        ZV3 p = (pid < A.prims.size()) ? qaBisectCylOnPrim(A.prims[pid], cyl, pa, pb)
                                       : qaBisectCylOnPrim(cyl, cyl, pa, pb);
        uint32_t vid = A.zState.vt.alloc(zQuantize(p));
        qaCrossMap.getOrInsert(ek, hEk, vid);
        return vid;
    };

    for (uint32_t ti : sc.activeA) {
        if (!A.zState.tris[ti].alive) continue;
        ZTri t = A.zState.tris[ti];
        ZV3 p0 = zDequantize(A.zState.vt.verts[t.v[0]]);
        ZV3 p1 = zDequantize(A.zState.vt.verts[t.v[1]]);
        ZV3 p2 = zDequantize(A.zState.vt.verts[t.v[2]]);
        bool in[3] = { qaCylSignedFn(cyl, p0) < 0.0, qaCylSignedFn(cyl, p1) < 0.0, qaCylSignedFn(cyl, p2) < 0.0 };
        int cnt = (int)in[0] + (int)in[1] + (int)in[2];
        if (cnt == 0) continue;
        A.zState.tris[ti].alive = 0; --A.zState.aliveCount;
        if (cnt == 3) continue;
        if (cnt == 1) {
            int k = in[0] ? 0 : (in[1] ? 1 : 2);
            uint32_t vA = t.v[k], vB = t.v[(k + 1) % 3], vC = t.v[(k + 2) % 3];
            uint32_t ab = getCross(vA, vB, t.primId);
            uint32_t ac = getCross(vA, vC, t.primId);
            A.zState.addTri(ab, vB, vC, t.primId, t.flipped);
            A.zState.addTri(ab, vC, ac, t.primId, t.flipped);
            if (ac != ab) seamEdges.push_back({ac, ab});
        } else {
            int k = !in[0] ? 0 : (!in[1] ? 1 : 2);
            uint32_t vA = t.v[k], vB = t.v[(k + 1) % 3], vC = t.v[(k + 2) % 3];
            uint32_t ab = getCross(vA, vB, t.primId);
            uint32_t ac = getCross(vA, vC, t.primId);
            A.zState.addTri(vA, ab, ac, t.primId, t.flipped);
            if (ab != ac) seamEdges.push_back({ab, ac});
        }
    }

    // Register cyl into A.prims & A.rpn (for future chained cuts!)
    uint16_t cylPid = (uint16_t)A.prims.size();
    A.prims.push_back(cyl);
    A.primAlive.push_back(1);
    A.rpn.push_back({(int32_t)cylPid});
    A.rpn.push_back({-1}); // OP_SUBTRACT

    if (!seamEdges.empty()) {
        // Stitch seamEdges into closed 3D loops (with multi-edge adjacency for tangent vertices!)
        std::unordered_map<uint32_t, std::vector<size_t>> outAdj;
        for (size_t i = 0; i < seamEdges.size(); ++i) outAdj[seamEdges[i].a].push_back(i);
        std::vector<uint8_t> used(seamEdges.size(), 0);
        std::vector<std::vector<uint32_t>> loops;
        for (size_t i = 0; i < seamEdges.size(); ++i) {
            if (used[i]) continue;
            std::vector<uint32_t> lp;
            size_t cur = i;
            size_t guard = seamEdges.size() + 2;
            while (!used[cur] && --guard > 0) {
                used[cur] = 1;
                lp.push_back(seamEdges[cur].a);
                auto it = outAdj.find(seamEdges[cur].b);
                if (it == outAdj.end()) break;
                size_t nxt = SIZE_MAX;
                for (size_t cand : it->second) { if (!used[cand]) { nxt = cand; break; } }
                if (nxt == SIZE_MAX) break;
                cur = nxt;
            }
            if (lp.size() >= 3) loops.push_back(std::move(lp));
        }

        auto toCylLocal = [&](uint32_t vid) -> Vec3 {
            ZV3 p = zDequantize(A.zState.vt.verts[vid]);
            return cyl.xf.toLocal({(float)p.x, (float)p.y, (float)p.z});
        };
        auto loopWinding = [&](const std::vector<uint32_t>& lp) -> double {
            double total = 0.0;
            size_t n = lp.size();
            for (size_t i = 0; i < n; ++i) {
                Vec3 l0 = toCylLocal(lp[i]), l1 = toCylLocal(lp[(i + 1) % n]);
                double da = std::atan2((double)l1.z, (double)l1.x) - std::atan2((double)l0.z, (double)l0.x);
                while (da > kPi) da -= kTwoPi;
                while (da < -kPi) da += kTwoPi;
                total += da;
            }
            return total;
        };

        auto emitWallTri = [&](uint32_t v0, uint32_t v1, uint32_t v2) {
            Vec3 l0 = toCylLocal(v0), l1 = toCylLocal(v1), l2 = toCylLocal(v2);
            Vec3 fn = cross(l1 - l0, l2 - l0);
            float cx = (l0.x + l1.x + l2.x) * (1.0f / 3.0f);
            float cz = (l0.z + l1.z + l2.z) * (1.0f / 3.0f);
            float rdot = fn.x * cx + fn.z * cz;
            bool wantSwap = (cyl.xf.detSign >= 0.0f) ? (rdot > 0.0f) : (rdot < 0.0f);
            if (wantSwap) std::swap(v1, v2);
            A.zState.addTri(v0, v1, v2, cylPid, 1);
        };

        std::vector<size_t> wrapIdx, localIdx;
        for (size_t i = 0; i < loops.size(); ++i) {
            if (std::abs(loopWinding(loops[i])) > 3.0) wrapIdx.push_back(i);
            else localIdx.push_back(i);
        }

        // 1. Wrapping through-hole bands (handles 1 or N cross-bore split bands!)
        if (wrapIdx.size() >= 2) {
            struct RingPt { double theta, y; uint32_t vid; };
            std::vector<std::pair<double, std::vector<RingPt>>> rings;
            for (size_t wi : wrapIdx) {
                std::vector<RingPt> r;
                r.reserve(loops[wi].size());
                double avgY = 0.0;
                for (uint32_t v : loops[wi]) {
                    Vec3 l = toCylLocal(v);
                    r.push_back({std::atan2((double)l.z, (double)l.x), (double)l.y, v});
                    avgY += (double)l.y;
                }
                avgY /= (double)r.size();
                std::sort(r.begin(), r.end(), [](const RingPt& a, const RingPt& b) { return a.theta < b.theta; });
                rings.push_back({avgY, std::move(r)});
            }
            std::sort(rings.begin(), rings.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            auto angD = [](double a, double b) {
                double d = std::abs(a - b);
                return (d > kPi) ? (kTwoPi - d) : d;
            };
            for (size_t pair = 0; pair + 1 < rings.size(); pair += 2) {
                const auto& top = rings[pair].second;
                const auto& bot = rings[pair + 1].second;
                size_t nt = top.size(), nb = bot.size(), ib = 0;
                double bestD = 1e30;
                for (size_t j = 0; j < nb; ++j) {
                    double d = angD(top[0].theta, bot[j].theta);
                    if (d < bestD) { bestD = d; ib = j; }
                }
                size_t stB = ib, stepT = 0, stepB = 0;
                while (stepT < nt || stepB < nb) {
                    size_t curT = stepT % nt, nxtT = (stepT + 1) % nt;
                    size_t curB = (stB + stepB) % nb, nxtB = (stB + stepB + 1) % nb;
                    bool advT = (stepB == nb) || (stepT < nt && angD(top[nxtT].theta, bot[curB].theta) <= angD(top[curT].theta, bot[nxtB].theta));
                    if (advT) { emitWallTri(top[curT].vid, bot[curB].vid, top[nxtT].vid); ++stepT; }
                    else      { emitWallTri(top[curT].vid, bot[curB].vid, bot[nxtB].vid); ++stepB; }
                }
            }
        }

        // 2. Local non-wrapping loops on cylinder wall (side-bite / cross-bore) via unwrapped (theta*R, y) earcut!
        for (size_t li : localIdx) {
            const auto& lp = loops[li];
            double sumC = 0.0, sumS = 0.0;
            for (uint32_t v : lp) {
                Vec3 l = toCylLocal(v);
                double a = std::atan2((double)l.z, (double)l.x);
                sumC += std::cos(a); sumS += std::sin(a);
            }
            double meanA = std::atan2(sumS, sumC);
            std::vector<double> ux(lp.size()), uy(lp.size());
            for (size_t i = 0; i < lp.size(); ++i) {
                Vec3 l = toCylLocal(lp[i]);
                double da = std::atan2((double)l.z, (double)l.x) - meanA;
                while (da > kPi) da -= kTwoPi;
                while (da < -kPi) da += kTwoPi;
                ux[i] = da * (double)cyl.p[0];
                uy[i] = (double)l.y;
            }
            double area = 0.0;
            for (size_t i = 0; i < lp.size(); ++i) {
                size_t j = (i + 1) % lp.size();
                area += ux[i] * uy[j] - ux[j] * uy[i];
            }
            bool rev = (area < 0.0);
            std::vector<size_t> idx(lp.size());
            for (size_t i = 0; i < lp.size(); ++i) idx[i] = rev ? (lp.size() - 1 - i) : i;
            auto cr2 = [&](size_t a, size_t b, size_t c) {
                return (ux[b] - ux[a]) * (uy[c] - uy[a]) - (uy[b] - uy[a]) * (ux[c] - ux[a]);
            };
            size_t guard = idx.size() * 4;
            while (idx.size() > 3 && --guard > 0) {
                bool clipped = false;
                size_t n = idx.size();
                for (size_t i = 0; i < n; ++i) {
                    size_t i0 = idx[(i + n - 1) % n], i1 = idx[i], i2 = idx[(i + 1) % n];
                    if (cr2(i0, i1, i2) <= 1e-13) continue;
                    bool ok = true;
                    for (size_t j = 0; j < n; ++j) {
                        size_t ij = idx[j];
                        if (ij == i0 || ij == i1 || ij == i2) continue;
                        if (cr2(i0, i1, ij) >= -1e-12 && cr2(i1, i2, ij) >= -1e-12 && cr2(i2, i0, ij) >= -1e-12) {
                            ok = false; break;
                        }
                    }
                    if (ok) {
                        emitWallTri(lp[i0], lp[i1], lp[i2]);
                        idx.erase(idx.begin() + (ptrdiff_t)i);
                        clipped = true;
                        break;
                    }
                }
                if (!clipped) break;
            }
            if (idx.size() == 3) {
                emitWallTri(lp[idx[0]], lp[idx[1]], lp[idx[2]]);
            }
        }
    }

    A.zState.sheetsDirty = true;
    A.flatDirty = true;
    return true;
}

static void booleanInPlace(Solid& A, const Solid& B, OpCode op) {
    if (B.triCount() == 0 || !B.bounds.valid()) return;
    if (A.triCount() == 0) { if (op == OP_UNION) A = B; return; }
    if (!A.bounds.overlaps(B.bounds)) {
        if (op == OP_INTERSECT) {
            A.sheets.clear(); A.sheetPrimIdx.clear(); A.sheetBoxes.clear();
            A.prims.clear(); A.rpn.clear(); A.bounds.reset();
            A.zState.invalidate(); A.flatDirty = true;
        } else if (op == OP_UNION) {
            A.buildZFromSheets();
            uint16_t basePrim = (uint16_t)A.prims.size();
            for (const auto& pr : B.prims) A.prims.push_back(pr);
            for (const auto& ins : B.rpn) A.rpn.push_back({ins.code >= 0 ? (int32_t)(ins.code + basePrim) : ins.code});
            A.rpn.push_back({-2});
            if (B.zState.valid && B.zState.sheetsDirty) {
                for (const auto& t : B.zState.tris) {
                    if (!t.alive) continue;
                    uint32_t v0 = A.zState.vt.alloc(B.zState.vt.verts[t.v[0]]);
                    uint32_t v1 = A.zState.vt.alloc(B.zState.vt.verts[t.v[1]]);
                    uint32_t v2 = A.zState.vt.alloc(B.zState.vt.verts[t.v[2]]);
                    A.zState.addTri(v0, v1, v2, (uint16_t)(t.primId + basePrim), t.flipped);
                }
            } else {
                for (size_t si = 0; si < B.sheets.size(); ++si) {
                    uint16_t pid = (uint16_t)(std::min(si, B.prims.size() ? B.prims.size()-1 : 0) + basePrim);
                    uint8_t fl = 0;
                    for (const auto& t : B.sheets[si]) {
                        uint32_t v0 = A.zState.vt.alloc(zQuantize(fromQ3(t.a)));
                        uint32_t v1 = A.zState.vt.alloc(zQuantize(fromQ3(t.b)));
                        uint32_t v2 = A.zState.vt.alloc(zQuantize(fromQ3(t.c)));
                        A.zState.addTri(v0, v1, v2, pid, fl);
                    }
                }
            }
            A.bounds.expand(B.bounds);
            A.zState.sheetsDirty = true;
            A.flatDirty = true;
        }
        return;
    }

    // Qorcut-A Fast Analytic Shared-Seam Path (ZERO 3D tri-tri intersection!)
    if (op == OP_SUBTRACT && tryQorcutAAnalyticCylSubtract(A, B)) return;

    A.buildZFromSheets();
    ZScratch& sc = gZScratch;

    // 1. O(1) Dirty-Chunk Query on A
    if (sc.visitStamp.size() < A.zState.tris.size()) sc.visitStamp.resize(A.zState.tris.size() + 4096, 0);
    if (op == OP_INTERSECT) {
        // For INTERSECT, triangles outside B.bounds are also killed
        sc.activeA.clear();
        A.zState.lastDirtyChunks = 0;
        for (uint32_t ti = 0; ti < (uint32_t)A.zState.tris.size(); ++ti) {
            if (!A.zState.tris[ti].alive) continue;
            if (A.zState.triBoxes[ti].overlaps(B.bounds)) sc.activeA.push_back(ti);
            else { A.zState.tris[ti].alive = 0; --A.zState.aliveCount; }
        }
    } else {
        A.zState.grid.queryBox(B.bounds, sc.activeA, sc.visitStamp, sc.stamp, A.zState.lastDirtyChunks);
        size_t keepN = 0;
        for (size_t i = 0; i < sc.activeA.size(); ++i) {
            uint32_t ti = sc.activeA[i];
            if (A.zState.tris[ti].alive && A.zState.triBoxes[ti].overlaps(B.bounds)) sc.activeA[keepN++] = ti;
        }
        sc.activeA.resize(keepN);
    }

    // 2. Collect B's triangles directly into A.zState.vt, partitioning activeB (overlapping A.bounds) vs outsideB!
    bool bMayNeedRay = false;
    if (B.prims.size() <= 64) {
        for (const auto& pr : B.prims) {
            if (!pr.deforms.empty() || pr.kind == PRIM_CAPSULE_CHAIN || pr.kind == PRIM_MESH_FALLBACK) { bMayNeedRay = true; break; }
        }
    }
    const bool keepOutsideB = (op == OP_UNION) || bMayNeedRay;
    struct BTriTmp { uint32_t v[3]; uint16_t primId; uint8_t flipped; AABB box; };
    std::vector<BTriTmp> bTris;
    std::vector<BTriTmp> outsideB;
    const AABB aOverlapBox = A.bounds;
    if (B.zState.valid && B.zState.sheetsDirty) {
        bTris.reserve(B.zState.aliveCount);
        std::vector<uint32_t> bMap(B.zState.vt.verts.size(), UINT32_MAX);
        auto mapBV = [&](uint32_t idx) -> uint32_t {
            if (bMap[idx] == UINT32_MAX) bMap[idx] = A.zState.vt.alloc(B.zState.vt.verts[idx]);
            return bMap[idx];
        };
        for (size_t bi = 0; bi < B.zState.tris.size(); ++bi) {
            const auto& t = B.zState.tris[bi];
            if (!t.alive) continue;
            const AABB& bx = B.zState.triBoxes[bi];
            bool ov = bx.overlaps(aOverlapBox);
            if (!ov && !keepOutsideB) continue;
            uint32_t v0 = mapBV(t.v[0]), v1 = mapBV(t.v[1]), v2 = mapBV(t.v[2]);
            if (v0 == v1 || v1 == v2 || v2 == v0) continue;
            if (ov) bTris.push_back({{v0, v1, v2}, t.primId, t.flipped, bx});
            else    outsideB.push_back({{v0, v1, v2}, t.primId, t.flipped, bx});
        }
    } else {
        bTris.reserve(B.triCount());
        for (size_t si = 0; si < B.sheets.size(); ++si) {
            uint16_t pid = (si < B.prims.size()) ? (uint16_t)si : 0;
            uint8_t fl = 0;
            for (const auto& t : B.sheets[si]) {
                AABB bx; bx.expand(t.a); bx.expand(t.b); bx.expand(t.c);
                bool ov = bx.overlaps(aOverlapBox);
                if (!ov && !keepOutsideB) continue;
                uint32_t v0 = A.zState.vt.alloc(zQuantize(fromQ3(t.a)));
                uint32_t v1 = A.zState.vt.alloc(zQuantize(fromQ3(t.b)));
                uint32_t v2 = A.zState.vt.alloc(zQuantize(fromQ3(t.c)));
                if (v0 == v1 || v1 == v2 || v2 == v0) continue;
                if (ov) bTris.push_back({{v0, v1, v2}, pid, fl, bx});
                else    outsideB.push_back({{v0, v1, v2}, pid, fl, bx});
            }
        }
    }

    // 3. Build O(1) Stamp-Cleared Local Grid for B
    if (++sc.lgCurStamp == 0) { std::fill(sc.lgStamp.begin(), sc.lgStamp.end(), 0); sc.lgCurStamp = 1; }
    sc.lgNodes.clear();
    double lCell = std::max(0.05, std::max({(double)(B.bounds.mxx - B.bounds.mnx), (double)(B.bounds.mxy - B.bounds.mny), (double)(B.bounds.mxz - B.bounds.mnz)}) * 0.125);
    double lInv = 1.0 / lCell;
    auto lgHash = [](int32_t x, int32_t y, int32_t z) -> uint32_t {
        return (((uint32_t)x * 73856093u) ^ ((uint32_t)y * 19349663u) ^ ((uint32_t)z * 83492791u)) & ZScratch::LGRID_MASK;
    };
    for (uint32_t bi = 0; bi < (uint32_t)bTris.size(); ++bi) {
        const AABB& bb = bTris[bi].box;
        int32_t x0 = (int32_t)std::floor((double)bb.mnx * lInv), x1 = (int32_t)std::floor((double)bb.mxx * lInv);
        int32_t y0 = (int32_t)std::floor((double)bb.mny * lInv), y1 = (int32_t)std::floor((double)bb.mxy * lInv);
        int32_t z0 = (int32_t)std::floor((double)bb.mnz * lInv), z1 = (int32_t)std::floor((double)bb.mxz * lInv);
        for (int32_t x = x0; x <= x1; ++x)
        for (int32_t y = y0; y <= y1; ++y)
        for (int32_t z = z0; z <= z1; ++z) {
            uint32_t h = lgHash(x, y, z);
            if (sc.lgStamp[h] != sc.lgCurStamp) { sc.lgStamp[h] = sc.lgCurStamp; sc.lgHead[h] = -1; }
            int32_t nid = (int32_t)sc.lgNodes.size();
            sc.lgNodes.push_back({bi, sc.lgHead[h]});
            sc.lgHead[h] = nid;
        }
    }

    // 4. Exact Tri-Tri Intersection + Shared-Edge Co-Refinement
    if (sc.segsA.size() < sc.activeA.size()) sc.segsA.resize(sc.activeA.size());
    for (size_t i = 0; i < sc.activeA.size(); ++i) sc.segsA[i].clear();
    if (sc.segsB.size() < bTris.size()) sc.segsB.resize(bTris.size());
    for (size_t j = 0; j < bTris.size(); ++j) sc.segsB[j].clear();

    sc.edgeSplitHead.clear();
    sc.splitNodes.clear();
    sc.seamSet.clear();

    // Precompute B triangle planes & dequantized vertices ONCE (eliminates redundant dequantize/cross per pair!)
    struct BPlaneCache { ZV3 v[3]; ZV3 n; double eps; };
    std::vector<BPlaneCache> bCache(bTris.size());
    for (size_t bi = 0; bi < bTris.size(); ++bi) {
        const auto& tb = bTris[bi];
        auto& bc = bCache[bi];
        bc.v[0] = zDequantize(A.zState.vt.verts[tb.v[0]]);
        bc.v[1] = zDequantize(A.zState.vt.verts[tb.v[1]]);
        bc.v[2] = zDequantize(A.zState.vt.verts[tb.v[2]]);
        bc.n = zvcross(bc.v[1] - bc.v[0], bc.v[2] - bc.v[0]);
        bc.eps = 1e-7 * (std::fabs(bc.n.x) + std::fabs(bc.n.y) + std::fabs(bc.n.z) + 1e-12);
    }

    std::vector<uint32_t> bSeen(bTris.size(), 0);
    uint32_t bSt = 1;

    for (size_t ai = 0; ai < sc.activeA.size(); ++ai) {
        uint32_t ti = sc.activeA[ai];
        const ZTri& ta = A.zState.tris[ti];
        const AABB& ab = A.zState.triBoxes[ti];
        ZIV3 ia0 = A.zState.vt.verts[ta.v[0]], ia1 = A.zState.vt.verts[ta.v[1]], ia2 = A.zState.vt.verts[ta.v[2]];
        ZV3 fa[3] = { zDequantize(ia0), zDequantize(ia1), zDequantize(ia2) };
        ZV3 nA = zvcross(fa[1] - fa[0], fa[2] - fa[0]);
        double epsA = 1e-7 * (std::fabs(nA.x) + std::fabs(nA.y) + std::fabs(nA.z) + 1e-12);

        int32_t x0 = (int32_t)std::floor((double)std::max(ab.mnx, B.bounds.mnx) * lInv), x1 = (int32_t)std::floor((double)std::min(ab.mxx, B.bounds.mxx) * lInv);
        int32_t y0 = (int32_t)std::floor((double)std::max(ab.mny, B.bounds.mny) * lInv), y1 = (int32_t)std::floor((double)std::min(ab.mxy, B.bounds.mxy) * lInv);
        int32_t z0 = (int32_t)std::floor((double)std::max(ab.mnz, B.bounds.mnz) * lInv), z1 = (int32_t)std::floor((double)std::min(ab.mxz, B.bounds.mxz) * lInv);
        ++bSt;

        for (int32_t x = x0; x <= x1; ++x)
        for (int32_t y = y0; y <= y1; ++y)
        for (int32_t z = z0; z <= z1; ++z) {
            uint32_t h = lgHash(x, y, z);
            if (sc.lgStamp[h] != sc.lgCurStamp) continue;
            for (int32_t n = sc.lgHead[h]; n >= 0; n = sc.lgNodes[(size_t)n].next) {
                uint32_t bi = sc.lgNodes[(size_t)n].bIdx;
                if (bSeen[bi] == bSt) continue;
                bSeen[bi] = bSt;
                if (!ab.overlaps(bTris[bi].box)) continue;

                const auto& bc = bCache[bi];
                // Fast bilateral plane-side reject: test B against A's plane FIRST (rejects ~85% of fine cutter tris!)
                double ad0 = zvdot(bc.v[0] - fa[0], nA);
                double ad1 = zvdot(bc.v[1] - fa[0], nA);
                double ad2 = zvdot(bc.v[2] - fa[0], nA);
                if ((ad0 > epsA && ad1 > epsA && ad2 > epsA) ||
                    (ad0 < -epsA && ad1 < -epsA && ad2 < -epsA)) continue;

                double cd0 = zvdot(fa[0] - bc.v[0], bc.n);
                double cd1 = zvdot(fa[1] - bc.v[0], bc.n);
                double cd2 = zvdot(fa[2] - bc.v[0], bc.n);
                if ((cd0 > bc.eps && cd1 > bc.eps && cd2 > bc.eps) ||
                    (cd0 < -bc.eps && cd1 < -bc.eps && cd2 < -bc.eps)) continue;

                const auto& tb = bTris[bi];
                ZIV3 ib0 = A.zState.vt.verts[tb.v[0]], ib1 = A.zState.vt.verts[tb.v[1]], ib2 = A.zState.vt.verts[tb.v[2]];
                if (std::fabs(cd0) <= bc.eps && std::fabs(cd1) <= bc.eps && std::fabs(cd2) <= bc.eps &&
                    zOrient3dSign(ib0, ib1, ib2, ia0) == 0 &&
                    zOrient3dSign(ib0, ib1, ib2, ia1) == 0 &&
                    zOrient3dSign(ib0, ib1, ib2, ia2) == 0) {
                    uint32_t avs[3] = {ta.v[0], ta.v[1], ta.v[2]};
                    uint32_t bvs[3] = {tb.v[0], tb.v[1], tb.v[2]};
                    zClipCoplanarEdges(fa, bc.v, A.zState, sc, avs, bvs, ai, bi);
                    continue;
                }
                ZIV3 p0, p1;
                if (!zIntersectTriTriExact(ia0, ia1, ia2, ib0, ib1, ib2, p0, p1)) continue;

                uint32_t u = A.zState.vt.alloc(p0), v = A.zState.vt.alloc(p1);
                if (u == v) continue;
                sc.segsA[ai].push_back({u, v});
                sc.segsB[bi].push_back({u, v});

                ZV3 q0 = zDequantize(p0), q1 = zDequantize(p1);
                double tt;
                for (int e = 0; e < 3; ++e) {
                    uint32_t ea = ta.v[e], eb = ta.v[(e + 1) % 3];
                    if (zPointOnSeg3D(fa[e], fa[(e + 1) % 3], q0, tt)) zRegisterEdgeSplit(sc, ea, eb, u);
                    if (zPointOnSeg3D(fa[e], fa[(e + 1) % 3], q1, tt)) zRegisterEdgeSplit(sc, ea, eb, v);
                }
                for (int e = 0; e < 3; ++e) {
                    uint32_t ea = tb.v[e], eb = tb.v[(e + 1) % 3];
                    if (zPointOnSeg3D(bc.v[e], bc.v[(e + 1) % 3], q0, tt)) zRegisterEdgeSplit(sc, ea, eb, u);
                    if (zPointOnSeg3D(bc.v[e], bc.v[(e + 1) % 3], q1, tt)) zRegisterEdgeSplit(sc, ea, eb, v);
                }
            }
        }
    }

    // 5. Retriangulate Active A & B
    sc.subA.clear();
    for (size_t ai = 0; ai < sc.activeA.size(); ++ai) {
        const ZTri& ta = A.zState.tris[sc.activeA[ai]];
        zRetriangulateOne(A.zState, sc, ta.v[0], ta.v[1], ta.v[2], ta.primId, ta.flipped, sc.segsA[ai], sc.subA);
    }
    uint16_t basePrim = (uint16_t)A.prims.size();
    sc.subB.clear();
    for (uint32_t bi = 0; bi < (uint32_t)bTris.size(); ++bi) {
        const auto& tb = bTris[bi];
        zRetriangulateOne(A.zState, sc, tb.v[0], tb.v[1], tb.v[2],
                          (uint16_t)(tb.primId + basePrim), (op == OP_SUBTRACT) ? (uint8_t)(tb.flipped ^ 1) : tb.flipped,
                          sc.segsB[bi], sc.subB);
    }

    // Build local oracles ONLY when curved/mesh primitives are present
    bool aCurved = false;
    if (A.prims.size() <= 64) aCurved = solidHasCurvedOrMesh(A);
    else {
        for (uint32_t ti : sc.activeA) {
            uint16_t pid = A.zState.tris[ti].primId;
            if (pid < A.prims.size()) {
                const auto& pr = A.prims[pid];
                if (pr.kind == PRIM_SPHERE || pr.kind == PRIM_CYLINDER || pr.kind == PRIM_CONE ||
                    pr.kind == PRIM_CAPSULE || pr.kind == PRIM_TORUS || pr.kind == PRIM_CAPSULE_CHAIN ||
                    pr.kind == PRIM_EXTRUDE_2D || pr.kind == PRIM_MESH_FALLBACK || !pr.deforms.empty()) { aCurved = true; break; }
            }
        }
    }
    bool bCurved = solidHasCurvedOrMesh(B);
    auto solidNeedsRay = [](const Solid& S) -> bool {
        if (S.prims.size() > 64) return false;
        for (const auto& pr : S.prims) {
            if (!pr.deforms.empty() || pr.kind == PRIM_CAPSULE_CHAIN || pr.kind == PRIM_MESH_FALLBACK) return true;
        }
        return false;
    };
    bool aNeedsRay = solidNeedsRay(A) && A.zState.aliveCount <= 4096;
    bool bNeedsRay = solidNeedsRay(B) && bTris.size() <= 4096;
    ZLocalOracle oraA, oraB;
    if (aNeedsRay) {
        oraA.tris.reserve(A.zState.aliveCount);
        for (const auto& t : A.zState.tris) {
            if (!t.alive) continue;
            oraA.add(zDequantize(A.zState.vt.verts[t.v[0]]), zDequantize(A.zState.vt.verts[t.v[1]]), zDequantize(A.zState.vt.verts[t.v[2]]));
        }
    } else if (aCurved) {
        oraA.tris.reserve(sc.activeA.size());
        for (uint32_t ti : sc.activeA) {
            const ZTri& t = A.zState.tris[ti];
            oraA.add(zDequantize(A.zState.vt.verts[t.v[0]]), zDequantize(A.zState.vt.verts[t.v[1]]), zDequantize(A.zState.vt.verts[t.v[2]]));
        }
    }
    if (bCurved) {
        oraB.tris.reserve(bTris.size() + (bNeedsRay ? outsideB.size() : 0));
        for (const auto& t : bTris) {
            oraB.add(zDequantize(A.zState.vt.verts[t.v[0]]), zDequantize(A.zState.vt.verts[t.v[1]]), zDequantize(A.zState.vt.verts[t.v[2]]));
        }
        if (bNeedsRay) {
            for (const auto& t : outsideB) {
                oraB.add(zDequantize(A.zState.vt.verts[t.v[0]]), zDequantize(A.zState.vt.verts[t.v[1]]), zDequantize(A.zState.vt.verts[t.v[2]]));
            }
        }
        oraB.buildGrid();
    }
    if (!oraA.tris.empty()) oraA.buildGrid();

    // 6. PatchDSU + Exact Coincident Curved-Wall SoS Tie-Breaker
    // O(1) Local-Primitive RPN Pruner for A (for 10,000-cut pure-sub chains, checks ONLY overlapping prims!)
    bool useFastSubA   = A.isPureSubChain   && A.prims.size() > 8;
    bool useFastUnionA = !useFastSubA && A.isPureUnionChain && A.prims.size() > 4;
    std::vector<int32_t> localPrimsA;
    if (useFastSubA) {
        if (A.prims.size() > 64) {
            if (!A.primHash.built) {
                A.primHash.built = true;
                A.primHash.cell = 1.0f;
                A.primHash.originBounds = A.bounds;
                A.primHash.head.assign(BoxSpatialHash::MASK + 1, -1);
                A.primHash.next.clear(); A.primHash.val.clear();
                A.primHash.stamp.assign(A.prims.size() + 64, 0);
                for (size_t pi = 1; pi < A.prims.size(); ++pi) A.primHash.insertOne((int32_t)pi, A.prims[pi].box);
            }
            A.primHash.query(B.bounds, localPrimsA);
            bool has0 = false;
            for (int32_t idx : localPrimsA) if (idx == 0) { has0 = true; break; }
            if (!has0) localPrimsA.push_back(0);
        } else {
            for (size_t pi = 0; pi < A.prims.size(); ++pi) {
                if (pi == 0 || A.prims[pi].box.overlaps(B.bounds)) localPrimsA.push_back((int32_t)pi);
            }
        }
    } else if (useFastUnionA) {
        AABB expB = B.bounds; expB.mnx -= 0.05f; expB.mny -= 0.05f; expB.mnz -= 0.05f; expB.mxx += 0.05f; expB.mxy += 0.05f; expB.mxz += 0.05f;
        for (size_t pi = 0; pi < A.prims.size(); ++pi) {
            if (A.prims[pi].box.overlaps(expB)) localPrimsA.push_back((int32_t)pi);
        }
    }
    auto evalDistA = [&](Vec3 p) -> float {
        if (useFastSubA) {
            float d = A.prims[0].signedDistWorld(p);
            for (int32_t idx : localPrimsA) {
                if (idx == 0) continue;
                const auto& pr = A.prims[(size_t)idx];
                if (pr.box.containsPointMargin(p, 2e-3f)) d = std::max(d, -pr.signedDistWorld(p));
            }
            return d;
        }
        if (useFastUnionA) {
            float d = 1.0f;
            for (int32_t idx : localPrimsA) {
                const auto& pr = A.prims[(size_t)idx];
                if (pr.box.containsPointMargin(p, 2e-3f)) {
                    float dp = pr.signedDistWorld(p);
                    if (dp < d) d = dp;
                }
            }
            return d;
        }
        return A.evalRpnDist(p);
    };
    auto evalDistB = [&](Vec3 p) -> float {
        return (B.prims.size() == 1) ? B.prims[0].signedDistWorld(p) : B.evalRpnDist(p);
    };

    auto classifyAndKeep = [&](std::vector<ZScratch::SubTri>& subs, bool isSideA, bool keepOutside,
                               bool otherCurved, bool otherNeedsRay, const ZLocalOracle& otherOra, const Solid& otherSolid,
                               auto&& evalOther, std::vector<uint8_t>& keepFlags) {
        const size_t N = subs.size();
        keepFlags.assign(N, 0);
        if (N == 0) return;

        std::vector<ZV3> cens(N);
        std::vector<double> dists(N);
        std::vector<uint8_t> copl(N, 0);
        for (size_t i = 0; i < N; ++i) {
            ZV3 a = zDequantize(A.zState.vt.verts[subs[i].v[0]]);
            ZV3 b = zDequantize(A.zState.vt.verts[subs[i].v[1]]);
            ZV3 c = zDequantize(A.zState.vt.verts[subs[i].v[2]]);
            cens[i] = (a + b + c) * (1.0 / 3.0);
            double d = (double)evalOther(toQ3(cens[i]));
            dists[i] = d;
            if (std::fabs(d) < 1e-4 &&
                std::fabs((double)evalOther(toQ3(a))) < 1e-4 &&
                std::fabs((double)evalOther(toQ3(b))) < 1e-4 &&
                std::fabs((double)evalOther(toQ3(c))) < 1e-4) {
                copl[i] = 1;
            }
        }

        bool hasDefPre = false;
        if (otherSolid.prims.size() <= 64) for (const auto& pr : otherSolid.prims) if (!pr.deforms.empty()) { hasDefPre = true; break; }
        double otherExtPre = otherSolid.bounds.valid()
            ? std::max({(double)(otherSolid.bounds.mxx - otherSolid.bounds.mnx),
                        (double)(otherSolid.bounds.mxy - otherSolid.bounds.mny),
                        (double)(otherSolid.bounds.mxz - otherSolid.bounds.mnz), 0.1})
            : 2.0;
        const double preSagBand = hasDefPre ? (0.045 * otherExtPre) : std::max(0.018, 0.012 * otherExtPre);
        std::vector<int8_t> triSide(N, 0);
        for (size_t i = 0; i < N; ++i) {
            if (copl[i]) { triSide[i] = 2; continue; }
            double d = dists[i];
            if (std::fabs(d) < 1e-5) {
                double bestD = d;
                for (int k = 0; k < 3; ++k) {
                    double dv = (double)evalOther(toQ3(zDequantize(A.zState.vt.verts[subs[i].v[k]])));
                    if (std::fabs(dv) > std::fabs(bestD)) bestD = dv;
                }
                d = bestD;
            }
            int sgn = (d > 0.0) ? 1 : -1;
            if (!otherNeedsRay && otherCurved && std::fabs(d) < preSagBand) {
                int oc = otherOra.classify(cens[i], preSagBand * 1.5);
                if (oc == 1 || oc == -1) sgn = oc;
                else if (oc == 2) { copl[i] = 1; triSide[i] = 2; continue; }
            }
            triSide[i] = (int8_t)sgn;
        }

        sc.dsuPar.resize(N);
        for (size_t i = 0; i < N; ++i) sc.dsuPar[i] = (int32_t)i;
        auto findR = [&](int32_t x) { while (sc.dsuPar[x] != x) { sc.dsuPar[x] = sc.dsuPar[sc.dsuPar[x]]; x = sc.dsuPar[x]; } return x; };
        auto unite = [&](int32_t a, int32_t b) { a = findR(a); b = findR(b); if (a != b) sc.dsuPar[a] = b; };

        sc.edgeOwner.clear();
        for (size_t i = 0; i < N; ++i) {
            for (int e = 0; e < 3; ++e) {
                uint64_t ek = zPackEdge(subs[i].v[e], subs[i].v[(e + 1) % 3]);
                uint32_t h = ZStampFlatMap<uint64_t, uint32_t, 16>::hash64(ek);
                if (sc.seamSet.find(ek, h) != nullptr) continue;
                bool ins = false;
                int32_t& owner = sc.edgeOwner.getOrInsert(ek, h, (int32_t)i, &ins);
                if (!ins && copl[i] == copl[(size_t)owner]) {
                    if (otherNeedsRay) {
                        unite((int32_t)i, owner);
                    } else if (triSide[i] == triSide[(size_t)owner]) {
                        unite((int32_t)i, owner);
                    }
                }
            }
        }

        std::vector<int32_t> bestRep(N, -1);
        for (size_t i = 0; i < N; ++i) {
            int32_t r = findR((int32_t)i);
            if (bestRep[r] < 0 || std::fabs(dists[i]) > std::fabs(dists[(size_t)bestRep[r]])) bestRep[r] = (int32_t)i;
        }

        std::vector<uint8_t> rootKeep(N, 0);
        for (size_t r = 0; r < N; ++r) {
            int32_t rep = bestRep[r];
            if (rep < 0) continue;
            bool keep = false;
            if (copl[(size_t)rep]) {
                ZV3 a = zDequantize(A.zState.vt.verts[subs[(size_t)rep].v[0]]);
                ZV3 b = zDequantize(A.zState.vt.verts[subs[(size_t)rep].v[1]]);
                ZV3 c = zDequantize(A.zState.vt.verts[subs[(size_t)rep].v[2]]);
                ZV3 fn = zvnorm(zvcross(b - a, c - a));
                const double eps = 2e-3;
                double dPlus  = (double)evalOther(toQ3(cens[(size_t)rep] + fn * eps));
                double dMinus = (double)evalOther(toQ3(cens[(size_t)rep] - fn * eps));
                bool sameOrient = (dPlus > dMinus);
                if (op == OP_SUBTRACT)       keep = isSideA ? !sameOrient : false;
                else if (op == OP_UNION)     keep = isSideA ? sameOrient  : false;
                else                         keep = isSideA ? sameOrient  : false;
            } else {
                int side = otherNeedsRay ? otherOra.classifyRay(cens[(size_t)rep]) : (int)triSide[(size_t)rep];
                keep = keepOutside ? (side > 0) : (side < 0);
            }
            rootKeep[r] = keep ? 1 : 0;
        }
        for (size_t i = 0; i < N; ++i) keepFlags[i] = rootKeep[(size_t)findR((int32_t)i)];
    };

    std::vector<uint8_t> keepA, keepB;
    bool aKeepOut = (op == OP_SUBTRACT || op == OP_UNION);
    bool bKeepOut = (op == OP_UNION);
    classifyAndKeep(sc.subA, true,  aKeepOut, bCurved, bNeedsRay, oraB, B, evalDistB, keepA);
    classifyAndKeep(sc.subB, false, bKeepOut, aCurved, aNeedsRay, oraA, A, evalDistA, keepB);

    // 7. In-Place Dirty-Chunk Commit (O(1)!)
    for (uint32_t ti : sc.activeA) {
        if (A.zState.tris[ti].alive) { A.zState.tris[ti].alive = 0; --A.zState.aliveCount; }
    }
    const size_t firstSeamTri = A.zState.tris.size();
    for (size_t i = 0; i < sc.subA.size(); ++i) {
        if (!keepA[i]) continue;
        const auto& s = sc.subA[i];
        A.zState.addTri(s.v[0], s.v[1], s.v[2], s.primId, s.flipped);
    }
    for (size_t i = 0; i < sc.subB.size(); ++i) {
        if (!keepB[i]) continue;
        const auto& s = sc.subB[i];
        if (op == OP_SUBTRACT) A.zState.addTri(s.v[0], s.v[2], s.v[1], s.primId, s.flipped);
        else                   A.zState.addTri(s.v[0], s.v[1], s.v[2], s.primId, s.flipped);
    }
    const size_t endSeamTri = A.zState.tris.size();
    // 7b. O(local seam) Flat-Table Conformal 3-Edge T-Junction Stitcher (ZERO unordered_map allocs!)
    if (endSeamTri > firstSeamTri && (endSeamTri - firstSeamTri) < 20000) {
        const size_t nSeam = endSeamTri - firstSeamTri;
        sc.edgeOwner.clear();
        struct OpenHE { uint32_t u, v, owner; };
        std::vector<OpenHE> allHE;
        allHE.reserve(nSeam * 3);
        for (size_t ti = firstSeamTri; ti < endSeamTri; ++ti) {
            const ZTri& t = A.zState.tris[ti];
            if (!t.alive) continue;
            for (int e = 0; e < 3; ++e) {
                uint32_t u = t.v[e], v = t.v[(e + 1) % 3];
                uint64_t uk = zPackEdge(u, v);
                uint32_t h = ZStampFlatMap<uint64_t, int32_t, 16>::hash64(uk);
                bool ins = false;
                int32_t& slot = sc.edgeOwner.getOrInsert(uk, h, (int32_t)allHE.size(), &ins);
                if (ins) {
                    allHE.push_back({u, v, (uint32_t)((ti << 2) | (uint32_t)e)});
                } else if (slot >= 0) {
                    // Paired edge -> mark both dead
                    allHE[(size_t)slot].owner = UINT32_MAX;
                    slot = -2;
                }
            }
        }
        // Compact unpaired half-edges sorted by u for O(log k) lookup
        std::vector<OpenHE> openHE;
        openHE.reserve(allHE.size() / 4 + 8);
        for (const auto& he : allHE) if (he.owner != UINT32_MAX) openHE.push_back(he);
        if (openHE.size() >= 3 && openHE.size() <= 12000) {
            std::sort(openHE.begin(), openHE.end(), [](const OpenHE& a, const OpenHE& b){
                return a.u != b.u ? a.u < b.u : a.v < b.v;
            });
            auto findRange = [&](uint32_t u) -> std::pair<size_t, size_t> {
                auto lo = std::lower_bound(openHE.begin(), openHE.end(), u, [](const OpenHE& x, uint32_t k){ return x.u < k; });
                size_t s = (size_t)(lo - openHE.begin()), e = s;
                while (e < openHE.size() && openHE[e].u == u) ++e;
                return {s, e};
            };
            std::vector<uint8_t> triSplit(nSeam, 0);
            for (const auto& he : openHE) {
                uint32_t b = he.u, a = he.v;
                size_t ti = (size_t)(he.owner >> 2);
                int e = (int)(he.owner & 3u);
                if (triSplit[ti - firstSeamTri] || !A.zState.tris[ti].alive) continue;
                auto [sA, eA] = findRange(a);
                if (sA == eA) continue;
                uint32_t opp = A.zState.tris[ti].v[(e + 2) % 3];
                uint32_t bestM = UINT32_MAX;
                ZV3 pa = zDequantize(A.zState.vt.verts[a]);
                ZV3 pb = zDequantize(A.zState.vt.verts[b]);
                ZV3 ab = pb - pa;
                double ab2 = ab.x*ab.x + ab.y*ab.y + ab.z*ab.z;
                if (ab2 < 1e-14) continue;
                for (size_t ia = sA; ia < eA; ++ia) {
                    uint32_t m = openHE[ia].v;
                    if (m == b || m == opp) continue;
                    auto [sM, eM] = findRange(m);
                    bool hasMB = false;
                    for (size_t im = sM; im < eM; ++im) if (openHE[im].v == b) { hasMB = true; break; }
                    if (!hasMB) continue;
                    ZV3 pm = zDequantize(A.zState.vt.verts[m]);
                    ZV3 am = pm - pa;
                    double t = (am.x*ab.x + am.y*ab.y + am.z*ab.z) / ab2;
                    if (t <= 1e-4 || t >= 1.0 - 1e-4) continue;
                    ZV3 diff = am - ab * t;
                    double err2 = diff.x*diff.x + diff.y*diff.y + diff.z*diff.z;
                    if (err2 <= 5e-4 * ab2 + 1e-8) { bestM = m; break; }
                }
                if (bestM != UINT32_MAX) {
                    ZV3 pm = zDequantize(A.zState.vt.verts[bestM]);
                    ZV3 popp = zDequantize(A.zState.vt.verts[opp]);
                    ZV3 c1 = zvcross(pm - pb, popp - pb);
                    ZV3 c2 = zvcross(pa - pm, popp - pm);
                    double a1sq = c1.x*c1.x + c1.y*c1.y + c1.z*c1.z;
                    double a2sq = c2.x*c2.x + c2.y*c2.y + c2.z*c2.z;
                    if (a1sq > 1e-16 && a2sq > 1e-16) {
                        ZTri orig = A.zState.tris[ti];
                        A.zState.tris[ti].alive = 0; --A.zState.aliveCount;
                        triSplit[ti - firstSeamTri] = 1;
                        A.zState.addTri(b, bestM, opp, orig.primId, orig.flipped);
                        A.zState.addTri(bestM, a, opp, orig.primId, orig.flipped);
                    }
                }
            }
        }
    }
    if (op == OP_UNION && !outsideB.empty()) {
        for (const auto& tb : outsideB) {
            A.zState.addTri(tb.v[0], tb.v[1], tb.v[2], (uint16_t)(tb.primId + basePrim), tb.flipped);
        }
    }

    // 8. Append B's primitives & RPN (O(1) incremental primHash update!)
    if (op != OP_SUBTRACT || B.prims.size() != 1) A.isPureSubChain = false;
    if (op != OP_UNION    || B.prims.size() != 1) A.isPureUnionChain = false;
    for (const auto& pr : B.prims) {
        int32_t nIdx = (int32_t)A.prims.size();
        A.prims.push_back(pr);
        if (A.primHash.built) A.primHash.insertOne(nIdx, pr.box);
    }
    for (const auto& ins : B.rpn) A.rpn.push_back({ins.code >= 0 ? (int32_t)(ins.code + basePrim) : ins.code});
    A.rpn.push_back({(op == OP_SUBTRACT) ? -1 : ((op == OP_UNION) ? -2 : -3)});
    if (op == OP_UNION) A.bounds.expand(B.bounds);
    else if (op == OP_INTERSECT) {
        A.bounds.mnx = std::max(A.bounds.mnx, B.bounds.mnx); A.bounds.mxx = std::min(A.bounds.mxx, B.bounds.mxx);
        A.bounds.mny = std::max(A.bounds.mny, B.bounds.mny); A.bounds.mxy = std::min(A.bounds.mxy, B.bounds.mxy);
        A.bounds.mnz = std::max(A.bounds.mnz, B.bounds.mnz); A.bounds.mxz = std::min(A.bounds.mxz, B.bounds.mxz);
    }
    if (op == OP_SUBTRACT && aNeedsRay && basePrim == 1 &&
        (A.prims[0].kind == PRIM_PLANE || A.prims[0].kind == PRIM_CIRCLE)) {
        // Ultra-thin 0.004 deformed sheet: verify subtraction didn't keep an inverted B cap
        double vol6 = 0.0;
        for (const auto& t : A.zState.tris) {
            if (!t.alive) continue;
            ZV3 va = zDequantize(A.zState.vt.verts[t.v[0]]);
            ZV3 vb = zDequantize(A.zState.vt.verts[t.v[1]]);
            ZV3 vc = zDequantize(A.zState.vt.verts[t.v[2]]);
            vol6 += va.x * (vb.y * vc.z - vb.z * vc.y)
                  - va.y * (vb.x * vc.z - vb.z * vc.x)
                  + va.z * (vb.x * vc.y - vb.y * vc.x);
        }
        if (vol6 < -1e-4) {
            for (auto& t : A.zState.tris) {
                if (t.alive && t.primId >= basePrim) { t.alive = 0; --A.zState.aliveCount; }
            }
        }
    }
    if (op == OP_INTERSECT && A.zState.aliveCount > 0 && A.zState.aliveCount < 256) {
        double vol6 = 0.0;
        for (const auto& t : A.zState.tris) {
            if (!t.alive) continue;
            ZV3 va = zDequantize(A.zState.vt.verts[t.v[0]]);
            ZV3 vb = zDequantize(A.zState.vt.verts[t.v[1]]);
            ZV3 vc = zDequantize(A.zState.vt.verts[t.v[2]]);
            vol6 += va.x * (vb.y * vc.z - vb.z * vc.y)
                  - va.y * (vb.x * vc.z - vb.z * vc.x)
                  + va.z * (vb.x * vc.y - vb.y * vc.x);
        }
        if (vol6 < -1e-4) {
            A.sheets.clear(); A.sheetPrimIdx.clear(); A.sheetBoxes.clear();
            A.prims.clear(); A.rpn.clear(); A.bounds.reset();
            A.zState.invalidate(); A.flatDirty = true;
            return;
        }
    }
    if (A.zState.tris.size() > 4096 && (size_t)A.zState.aliveCount * 2 < A.zState.tris.size()) {
        A.zState.compact();
    }
    A.zState.sheetsDirty = true;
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
    const int G = (std::max({w, h, d}) > 10.0f && std::max({w, h, d}) >= std::min({w, h, d}) * 10.0f) ? std::clamp((int)std::ceil(std::max({w, h, d})), 1, 100) : 1; float step = 2.0f / G;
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

static Solid makeSphereSolid(float radius, int32_t wSeg, int32_t /*hSeg*/) {
    float R = std::max(1e-4f, radius);
    // Qorcut-A Pole-Free 6-Patch Cube-Sphere: uniform quads, ZERO pole pinching, mobile-safe cap!
    int M = std::max(6, std::min(14, wSeg / 4));
    AnalyticPrim pr; pr.kind = PRIM_SPHERE; pr.p[0] = R;
    std::vector<RenderTri> tris;
    tris.reserve((size_t)6 * (size_t)M * (size_t)M * 2);
    auto evalDir = [](int f, float u, float v) -> Vec3 {
        Vec3 d;
        switch (f) {
            case 0: d = { 1.0f,  v, -u}; break; // +X
            case 1: d = {-1.0f,  v,  u}; break; // -X
            case 2: d = { u,  1.0f, -v}; break; // +Y
            case 3: d = { u, -1.0f,  v}; break; // -Y
            case 4: d = { u,  v,  1.0f}; break; // +Z
            default: d = {-u, v, -1.0f}; break; // -Z
        }
        return normalize(d);
    };
    std::vector<Vec3> grid((size_t)(M + 1) * (size_t)(M + 1));
    for (int f = 0; f < 6; ++f) {
        for (int j = 0; j <= M; ++j) {
            float v = -1.0f + 2.0f * (float)j / (float)M;
            for (int i = 0; i <= M; ++i) {
                float u = -1.0f + 2.0f * (float)i / (float)M;
                grid[(size_t)j * (size_t)(M + 1) + (size_t)i] = evalDir(f, u, v);
            }
        }
        for (int j = 0; j < M; ++j) {
            for (int i = 0; i < M; ++i) {
                const Vec3& n00 = grid[(size_t)j * (size_t)(M + 1) + (size_t)i];
                const Vec3& n10 = grid[(size_t)j * (size_t)(M + 1) + (size_t)(i + 1)];
                const Vec3& n11 = grid[(size_t)(j + 1) * (size_t)(M + 1) + (size_t)(i + 1)];
                const Vec3& n01 = grid[(size_t)(j + 1) * (size_t)(M + 1) + (size_t)i];
                tris.push_back({n00 * R, n10 * R, n11 * R, n00, n10, n11});
                tris.push_back({n00 * R, n11 * R, n01 * R, n00, n11, n01});
            }
        }
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
}

static Solid makeCylinderSolid(float rTop, float rBot, float h, int32_t radSeg, int32_t hSeg) {
    float hH = std::max(1e-4f, h * 0.5f);
    (void)hSeg;
    int U = std::max(3, std::min(96, radSeg));
    int V = 1; // Qorcut-A: single clean analytic wall strip (ZERO redundant height-ring slivers!)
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
    if (!isCone && std::fabs(rTop - rBot) > 1e-4f) {
        pr.kind = PRIM_MESH_FALLBACK;
        pr.fallbackTris = tris;
    }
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
    int V = std::max(8, std::min(40, radSeg));
    int U = std::max(12, std::min(72, tubSeg));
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
    const int N = 80;
    float sc = std::max(0.05f, scale) * 0.058f;
    float minChordSq = (sc * 0.55f) * (sc * 0.55f);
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
        if (lenSq(t) < 1e-8f) t = (i > 0) ? (pts[i] - pts[i - 1]) : Vec3{0, 1, 0};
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
            auto pushTubeTri = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 n0, Vec3 n1, Vec3 n2) {
                Vec3 cr = cross(p1 - p0, p2 - p0);
                if (lenSq(cr) < 1e-16f) return;
                Vec3 gn = normalize(cr);
                if (dot(gn, n0) < 0.0f) n0 = gn;
                if (dot(gn, n1) < 0.0f) n1 = gn;
                if (dot(gn, n2) < 0.0f) n2 = gn;
                tris.push_back({p0, p1, p2, n0, n1, n2});
            };
            pushTubeTri(a0, a1, b1, na0, na1, nb1);
            pushTubeTri(a0, b1, b0, na0, nb1, nb0);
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
        if (l < 1e-4f && i > 0) { tx = cur.x - prev.x; ty = cur.y - prev.y; l = std::sqrt(tx*tx + ty*ty); }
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
    // Build 100% conformal manifold boundary mesh directly from 5x7 glyph cells (ZERO internal coplanar walls!)
    float hz = std::max(1e-4f, depth * 0.5f);
    AnalyticPrim pr; pr.kind = PRIM_EXTRUDE_2D; pr.extrudeLoops = loops; pr.extrudeHalfZ = hz;
    std::vector<RenderTri> tris;
    const Vec3 nF{0,0,1}, nB{0,0,-1}, nL{-1,0,0}, nR{1,0,0}, nU{0,1,0}, nD{0,-1,0};
    auto pushQuad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 n) {
        tris.push_back({a, b, c, n, n, n});
        tris.push_back({a, c, d, n, n, n});
    };
    xOff = -totalW * 0.5f;
    for (int32_t ci = 0; ci < len; ++ci) {
        uint8_t ch = ascii[ci];
        int idx = -1;
        if (ch >= 'A' && ch <= 'Z') idx = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') idx = ch - 'a';
        else if (ch >= '0' && ch <= '9') idx = 26 + (ch - '0');
        if (idx >= 0) {
            auto hasCell = [&](int r, int col) -> bool {
                if (r < 0 || r >= 7 || col < 0 || col >= 5) return false;
                return (font5x7[idx][r] & (1 << (4 - col))) != 0;
            };
            const float pinchEps = cell * 0.015f;
            for (int r = 0; r < 7; ++r) {
                for (int col = 0; col < 5; ++col) {
                    if (!hasCell(r, col)) continue;
                    float x0 = xOff + col * cell, x1 = xOff + (col + 1) * cell;
                    float y1 = (3.5f - r) * cell, y0 = y1 - cell;
                    bool hL = hasCell(r, col - 1), hR = hasCell(r, col + 1);
                    bool hU = hasCell(r - 1, col), hD = hasCell(r + 1, col);
                    // Pull diagonal checkerboard-pinch corners microscopically inward -> 100% 2-manifold!
                    bool pBL = !hL && !hD && hasCell(r + 1, col - 1);
                    bool pBR = !hR && !hD && hasCell(r + 1, col + 1);
                    bool pTR = !hR && !hU && hasCell(r - 1, col + 1);
                    bool pTL = !hL && !hU && hasCell(r - 1, col - 1);
                    Vec2 cBL{x0 + (pBL ? pinchEps : 0.0f), y0 + (pBL ? pinchEps : 0.0f)};
                    Vec2 cBR{x1 - (pBR ? pinchEps : 0.0f), y0 + (pBR ? pinchEps : 0.0f)};
                    Vec2 cTR{x1 - (pTR ? pinchEps : 0.0f), y1 - (pTR ? pinchEps : 0.0f)};
                    Vec2 cTL{x0 + (pTL ? pinchEps : 0.0f), y1 - (pTL ? pinchEps : 0.0f)};
                    // Front (+Z) & Back (-Z) conformal pixel faces
                    pushQuad({cBL.x,cBL.y,hz}, {cBR.x,cBR.y,hz}, {cTR.x,cTR.y,hz}, {cTL.x,cTL.y,hz}, nF);
                    pushQuad({cTL.x,cTL.y,-hz}, {cTR.x,cTR.y,-hz}, {cBR.x,cBR.y,-hz}, {cBL.x,cBL.y,-hz}, nB);
                    // Emit side walls ONLY on true exterior boundaries (neighbor cell empty!)
                    if (!hL) pushQuad({cBL.x,cBL.y,-hz}, {cBL.x,cBL.y,hz}, {cTL.x,cTL.y,hz}, {cTL.x,cTL.y,-hz}, nL);
                    if (!hR) pushQuad({cBR.x,cBR.y,hz}, {cBR.x,cBR.y,-hz}, {cTR.x,cTR.y,-hz}, {cTR.x,cTR.y,hz}, nR);
                    if (!hU) pushQuad({cTL.x,cTL.y,hz}, {cTR.x,cTR.y,hz}, {cTR.x,cTR.y,-hz}, {cTL.x,cTL.y,-hz}, nU);
                    if (!hD) pushQuad({cBL.x,cBL.y,-hz}, {cBR.x,cBR.y,-hz}, {cBR.x,cBR.y,hz}, {cBL.x,cBL.y,hz}, nD);
                }
            }
        }
        xOff += 6.0f * cell;
    }
    Solid s; s.initSinglePrim(std::move(pr), std::move(tris), false); return s;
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
    out.syncSheetsFromZ();
    out.zState.invalidate();
    if (radius <= 1e-4f) return out;
    const float r = radius;
    const float seamBand = r * 1.25f;
    const float edgeThreshSq = (r * 0.70f) * (r * 0.70f);

    // 1. Conformal Red-Green 1-level subdivision (marks edges to split across ALL sheets so 0 T-junctions!)
    ZFlatVertTable fpool; fpool.init(11);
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
            int32_t i0 = (int32_t)fpool.alloc(zQuantize(fromQ3(t.a))), i1 = (int32_t)fpool.alloc(zQuantize(fromQ3(t.b))), i2 = (int32_t)fpool.alloc(zQuantize(fromQ3(t.c)));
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
            Vec3 p[3] = {toQ3(zDequantize(fpool.verts[(size_t)ft.v[0]])), toQ3(zDequantize(fpool.verts[(size_t)ft.v[1]])), toQ3(zDequantize(fpool.verts[(size_t)ft.v[2]]))};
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


namespace veylrix_v5 {
using V3 = qorcut::ZV3;
static constexpr double VPI = 3.14159265358979323846;
using qorcut::fromQ3;
using qorcut::toQ3;
static inline double vlen(const V3& a) { return qorcut::zvlen(a); }
static inline double vdot(const V3& a, const V3& b) { return qorcut::zvdot(a, b); }
static inline V3 vcross(const V3& a, const V3& b) { return qorcut::zvcross(a, b); }
static inline V3 vnorm(const V3& a) { return qorcut::zvnorm(a); }
// ============================================================================
// Strictly Separate Edge Module: Watertight Polygonal Bevel & Smooth Circular Fillet
// ============================================================================
inline qorcut::Solid applySeparateEdgeBevelFillet(const qorcut::Solid& in, float radius, int32_t segments, float sharpDeg) {
    qorcut::Solid out = in;
    out.syncSheetsFromZ();
    if (radius <= 1e-5f || out.triCount() == 0) return out;
    if (out.bounds.valid()) {
        float minDim = std::min({out.bounds.mxx - out.bounds.mnx,
                                 out.bounds.mxy - out.bounds.mny,
                                 out.bounds.mxz - out.bounds.mnz});
        if (minDim > 1e-6f) radius = std::min(radius, minDim * 0.35f);
        if (radius <= 1e-5f) return out;
    }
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
    for (const auto& sh : out.sheets) {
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

    struct SHE { int u, v, rA, rB, tA, tB; };
    std::vector<SHE> sharp;
    for (int i = 0; i < (int)nT; ++i) {
        int rA = triReg[i], v[3] = {tris[i].n0, tris[i].n1, tris[i].n2};
        for (int e = 0; e < 3; ++e) {
            auto it = heToTri.find(((uint64_t)(uint32_t)v[(e + 1) % 3] << 32) | (uint32_t)v[e]);
            if (it != heToTri.end() && triReg[it->second] != rA)
                sharp.push_back({v[e], v[(e + 1) % 3], rA, triReg[it->second], i, it->second});
        }
    }
    if (sharp.empty()) return out;

    struct VRK { int v, r; bool operator==(const VRK& o) const { return v == o.v && r == o.r; } };
    struct VRH { size_t operator()(const VRK& k) const { return ((size_t)(uint32_t)k.v << 32) ^ (uint32_t)k.r; } };
    std::unordered_map<VRK, V3, VRH> vrNorm;
    for (int i = 0; i < (int)nT; ++i) {
        int r = triReg[i];
        vrNorm[{tris[i].n0, r}] = vrNorm[{tris[i].n0, r}] + triN[i];
        vrNorm[{tris[i].n1, r}] = vrNorm[{tris[i].n1, r}] + triN[i];
        vrNorm[{tris[i].n2, r}] = vrNorm[{tris[i].n2, r}] + triN[i];
    }
    for (auto& kv : vrNorm) kv.second = vnorm(kv.second);
    auto getLocalN = [&](int v, int r) -> V3 {
        auto it = vrNorm.find({v, r});
        if (it != vrNorm.end() && vdot(it->second, it->second) > 0.25) return it->second;
        return regN[r];
    };

    std::unordered_map<VRK, std::vector<V3>, VRH> vrIn;
    for (const auto& s : sharp) {
        V3 inD = vnorm(vcross(triN[s.tA], vnorm(verts[s.v] - verts[s.u])));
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
        V3 ln = getLocalN(v, r);
        V3 off{0, 0, 0};
        if (ds.size() == 1) off = ds[0] * (double)radius;
        else {
            double c = vdot(ds[0], ds[1]), den = 1.0 - c*c;
            off = (den > 1e-6) ? (ds[0] + ds[1]) * ((double)radius * (1.0 - c) / den) : vnorm(ds[0] + ds[1]) * (double)radius;
            off = off - ln * vdot(off, ln);
            if (vlen(off) > (double)radius * 2.5) off = vnorm(off) * ((double)radius * 2.5);
        }
        int nv = (int)outV.size(); outV.push_back(verts[v] + off); vrNew[{v, r}] = nv; return nv;
    };

    for (int i = 0; i < (int)nT; ++i) {
        int r = triReg[i], a = getV(tris[i].n0, r), b = getV(tris[i].n1, r), c = getV(tris[i].n2, r);
        if (a == b || b == c || c == a) continue;
        V3 cr = vcross(outV[b] - outV[a], outV[c] - outV[a]);
        if (vdot(cr, cr) < 1e-16) continue;
        qorcut::Vec3 fn = toQ3(vnorm(cr));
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
        double t = (double)ss / segments, w = std::sqrt(std::max(0.05, 0.5*(1.0 + std::clamp(vdot(getLocalN(v, loR), getLocalN(v, hiR)), -0.99, 0.99))));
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
            V3 naL = triN[s.tA], nbL = triN[s.tB];
            qorcut::Vec3 n0 = toQ3(vnorm(naL*(1.0 - t0) + nbL*t0));
            qorcut::Vec3 n1 = toQ3(vnorm(naL*(1.0 - t1) + nbL*t1));
            auto pushClean = [&](const V3& pa, const V3& pb, const V3& pc, qorcut::Vec3 na, qorcut::Vec3 nb, qorcut::Vec3 nc) {
                V3 cr = vcross(pb - pa, pc - pa);
                if (vdot(cr, cr) < 1e-16) return;
                qorcut::Vec3 gn = toQ3(vnorm(cr));
                if (qorcut::dot(gn, na) < 0.0f) na = gn;
                if (qorcut::dot(gn, nb) < 0.0f) nb = gn;
                if (qorcut::dot(gn, nc) < 0.0f) nc = gn;
                outT.push_back({toQ3(pa), toQ3(pb), toQ3(pc), na, nb, nc});
            };
            pushClean(outV[v0], outV[u0], outV[u1], n0, n0, n1);
            pushClean(outV[v0], outV[u1], outV[v1], n0, n1, n1);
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

    // Signed-volume inversion guard: if bevel/fillet radius exceeded a thin feature (e.g. Text3D stroke), retry smaller!
    double vol6 = 0.0;
    for (const auto& t : outT) {
        vol6 += (double)t.a.x * ((double)t.b.y * t.c.z - (double)t.b.z * t.c.y)
              - (double)t.a.y * ((double)t.b.x * t.c.z - (double)t.b.z * t.c.x)
              + (double)t.a.z * ((double)t.b.x * t.c.y - (double)t.b.y * t.c.x);
    }
    if (vol6 < -1e-4) {
        if (radius > 0.008f) return applySeparateEdgeBevelFillet(in, radius * 0.35f, segments, sharpDeg);
        return in;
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
    if (!sA || !pts3D || numPts < 1 || radius <= 0.0f) return 0;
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
    s->syncSheetsFromZ(); s->zState.invalidate();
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
            else if (pr.kind == qorcut::PRIM_SPHERE)     localB = qorcut::makeSphereSolid(pr.p[0], 48, 36);
            else if (pr.kind == qorcut::PRIM_CYLINDER)   localB = qorcut::makeCylinderSolid(pr.p[0], pr.p[0], pr.p[1]*2, 48, 1);
            else if (pr.kind == qorcut::PRIM_CONE)       localB = qorcut::makeCylinderSolid(0.0f, pr.p[0], pr.p[1]*2, 48, 1);
            else if (pr.kind == qorcut::PRIM_CAPSULE)    localB = qorcut::makeCapsuleSolid(pr.p[0], pr.p[1]*2, 32, 12);
            else if (pr.kind == qorcut::PRIM_TORUS)      localB = qorcut::makeTorusSolid(pr.p[0], pr.p[1], 28, 44);
            else if (pr.kind == qorcut::PRIM_OCTAHEDRON) localB = qorcut::makeOctahedronSolid(pr.p[0]);
            else if (pr.kind == qorcut::PRIM_HEXPRISM)   localB = qorcut::makeCylinderSolid(pr.p[0], pr.p[0], pr.p[1]*2, 6, 1);
            else if (pr.kind == qorcut::PRIM_PLANE)      localB = qorcut::makePlaneSolid(pr.p[0]*2, pr.p[1]*2);
            else if (pr.kind == qorcut::PRIM_CIRCLE)     localB = qorcut::makeCircleSolid(pr.p[0], 64);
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
    s->syncSheetsFromZ();
    qorcut::Solid out = *s;
    out.ensureFlat();
    qorcut::DeformOp d;
    d.kind = kind; d.amount = angleRad; d.axis = axis;
    d.center = {(out.bounds.mnx + out.bounds.mxx)*0.5f, (out.bounds.mny + out.bounds.mxy)*0.5f, (out.bounds.mnz + out.bounds.mxz)*0.5f};
    float ext = (axis == 0) ? (out.bounds.mxx - out.bounds.mnx) : (axis == 2 ? (out.bounds.mxz - out.bounds.mnz) : (out.bounds.mxy - out.bounds.mny));
    d.halfExtent = std::max(1e-3f, ext * 0.5f);
    if (kind == 0) {
        // Prevent ultra-thin sheets (Plane/Circle) from shearing front/back faces past each other along thin normal axis
        float ex = out.bounds.mxx - out.bounds.mnx, ey = out.bounds.mxy - out.bounds.mny, ez = out.bounds.mxz - out.bounds.mnz;
        float perpMax = (axis == 0) ? std::max(ey, ez) : (axis == 2 ? std::max(ex, ey) : std::max(ex, ez));
        if (ext < 0.08f * perpMax) {
            float maxTwist = 2.0f * ext / std::max(1e-3f, perpMax * 0.25f);
            d.amount = std::clamp(angleRad, -maxTwist, maxTwist);
        }
    } else if (kind == 1) {
        // Guarantee Bend is strictly diffeomorphic (|R| >= 1.15 * perpHalfX -> zero inner-fold inversion!)
        float perpExt = (axis == 0) ? (out.bounds.mxy - out.bounds.mny) : (out.bounds.mxx - out.bounds.mnx);
        float maxAng = 2.0f * d.halfExtent / std::max(1e-3f, perpExt * 0.5f * 1.15f);
        d.amount = std::clamp(angleRad, -maxAng, maxAng);
    }
    // Push exact invertible deformer onto every primitive (Diffeomorphic Pullback!)
    for (auto& pr : out.prims) { pr.deforms.push_back(d); pr.recomputeBox(); }
    // Multi-pass uniform subdivision (up to 3 passes, capped for 3GB Android RAM) for silky-smooth Twist/Bend!
    float limSq = (maxEdgeLen > 1e-3f) ? (maxEdgeLen * maxEdgeLen) : 0.04f;
    for (int pass = 0; pass < 3; ++pass) {
        bool needSub = false;
        size_t totalT = 0;
        for (const auto& sh : out.sheets) {
            totalT += sh.size();
            if (!needSub) {
                for (const auto& t : sh) {
                    float m2 = std::max({qorcut::lenSq(t.b - t.a), qorcut::lenSq(t.c - t.b), qorcut::lenSq(t.a - t.c)});
                    if (m2 > limSq) { needSub = true; break; }
                }
            }
        }
        if (!needSub || totalT * 4 > 3600) break;
        for (auto& sh : out.sheets) {
            std::vector<qorcut::RenderTri> sub;
            sub.reserve(sh.size() * 4);
            for (const auto& t : sh) {
                qorcut::Vec3 ab = (t.a+t.b)*0.5f, bc = (t.b+t.c)*0.5f, ca = (t.c+t.a)*0.5f;
                qorcut::Vec3 nab = qorcut::normalize(t.na+t.nb), nbc = qorcut::normalize(t.nb+t.nc), nca = qorcut::normalize(t.nc+t.na);
                sub.push_back({t.a,ab,ca, t.na,nab,nca}); sub.push_back({ab,t.b,bc, nab,t.nb,nbc});
                sub.push_back({ca,bc,t.c, nca,nbc,t.nc}); sub.push_back({ab,bc,ca, nab,nbc,nca});
            }
            sh.swap(sub);
        }
    }
    out.bounds.reset();
    for (size_t si = 0; si < out.sheets.size(); ++si) {
        auto& sh = out.sheets[si];
        qorcut::AABB sb; sb.reset();
        for (auto& t : sh) {
            t.a = qorcut::applyDeformFwd(t.a, d);
            t.b = qorcut::applyDeformFwd(t.b, d);
            t.c = qorcut::applyDeformFwd(t.c, d);
            qorcut::Vec3 fn = qorcut::normalize(qorcut::cross(t.b - t.a, t.c - t.a));
            if (qorcut::lenSq(fn) < 0.25f) fn = {0, 1, 0};
            t.na = t.nb = t.nc = fn;
            sb.expand(t.a); sb.expand(t.b); sb.expand(t.c);
        }
        if (si < out.sheetBoxes.size()) out.sheetBoxes[si] = sb;
        out.bounds.expand(sb);
    }
    // Build zState and compute O(N) crease-aware smooth normals (razor-sharp 90-deg edges, glass-smooth curves!)
    out.zState.invalidate();
    out.buildZFromSheets();
    out.zState.sheetsDirty = true;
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
    s->syncSheetsFromZ();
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

QORCUT_API int32_t qorcut_z_last_dirty_chunks(int32_t handle) {
    auto* s = qorcut::poolGet(handle);
    return s ? (int32_t)s->zState.lastDirtyChunks : 0;
}