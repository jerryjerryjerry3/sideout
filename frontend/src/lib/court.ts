// Court model + homography math, mirrored from backend/sideout/court.py.
// Court coordinates are metres: x 0→9 (left→right as seen from the camera),
// y 0→18 (far end line → near end line), net at y = 9.

export type Pt = [number, number]
export type Mat3 = number[][]

export const COURT_W = 9
export const COURT_L = 18

export const KEYPOINTS: Record<string, Pt> = {
  far_left: [0, 0],
  far_right: [9, 0],
  far_attack_left: [0, 6],
  far_attack_right: [9, 6],
  center_left: [0, 9],
  center_right: [9, 9],
  near_attack_left: [0, 12],
  near_attack_right: [9, 12],
  near_left: [0, 18],
  near_right: [9, 18],
}

export const KEYPOINT_LABELS: Record<string, string> = {
  far_left: 'Far end · left corner',
  far_right: 'Far end · right corner',
  far_attack_left: 'Far 3 m line · left',
  far_attack_right: 'Far 3 m line · right',
  center_left: 'Centre line · left',
  center_right: 'Centre line · right',
  near_attack_left: 'Near 3 m line · left',
  near_attack_right: 'Near 3 m line · right',
  near_left: 'Near end · left corner',
  near_right: 'Near end · right corner',
}

export const COURT_LINES: Record<string, [Pt, Pt]> = {
  far_end: [[0, 0], [9, 0]],
  near_end: [[0, 18], [9, 18]],
  left_side: [[0, 0], [0, 18]],
  right_side: [[9, 0], [9, 18]],
  center: [[0, 9], [9, 9]],
  far_attack: [[0, 6], [9, 6]],
  near_attack: [[0, 12], [9, 12]],
}

export function apply(H: Mat3, [x, y]: Pt): Pt {
  const w = H[2][0] * x + H[2][1] * y + H[2][2]
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w]
}

export function invert(m: Mat3): Mat3 {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2]
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g
  const det = a * A + b * B + c * C
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ]
}

const mul = (A: Mat3, B: Mat3): Mat3 =>
  A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]))

/** Hartley normalisation: centre points, scale mean distance to √2. */
function normaliser(pts: Pt[]): Mat3 {
  const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length
  const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length
  const d = pts.reduce((s, p) => s + Math.hypot(p[0] - cx, p[1] - cy), 0) / pts.length || 1
  const k = Math.SQRT2 / d
  return [[k, 0, -k * cx], [0, k, -k * cy], [0, 0, 1]]
}

/** Solve A x = b (n×n) by Gaussian elimination with partial pivoting. */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length
  const M = A.map((r, i) => [...r, b[i]])
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r
    ;[M[c], M[p]] = [M[p], M[c]]
    if (Math.abs(M[c][c]) < 1e-12) throw new Error('degenerate point configuration')
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c]
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]
    }
  }
  const x = new Array(n).fill(0)
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n]
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]
    x[r] = s / M[r][r]
  }
  return x
}

/**
 * Least-squares homography mapping src → dst (≥4 correspondences).
 * Same result as the backend's cv2.findHomography(method=0) for live preview;
 * the backend recomputes and stores the authoritative one on save.
 */
export function fitHomography(src: Pt[], dst: Pt[]): Mat3 {
  if (src.length < 4) throw new Error('need at least 4 points')
  const Ts = normaliser(src), Td = normaliser(dst)
  const s = src.map((p) => apply(Ts, p)), d = dst.map((p) => apply(Td, p))
  // Normal equations for h (h33 = 1): rows [x y 1 0 0 0 -ux -uy] · h = u, etc.
  const AtA = Array.from({ length: 8 }, () => new Array(8).fill(0))
  const Atb = new Array(8).fill(0)
  s.forEach(([x, y], i) => {
    const [u, v] = d[i]
    for (const [row, rhs] of [
      [[x, y, 1, 0, 0, 0, -u * x, -u * y], u],
      [[0, 0, 0, x, y, 1, -v * x, -v * y], v],
    ] as [number[], number][]) {
      for (let a = 0; a < 8; a++) {
        Atb[a] += row[a] * rhs
        for (let b = 0; b < 8; b++) AtA[a][b] += row[a] * row[b]
      }
    }
  })
  const h = solve(AtA, Atb)
  const Hn: Mat3 = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]]
  const H = mul(mul(invert(Td), Hn), Ts)
  return H.map((r) => r.map((v) => v / H[2][2]))
}

/** Image→court homography from named image keypoints. */
export function homographyFromKeypoints(pts: Record<string, Pt>): Mat3 | null {
  const names = Object.keys(pts).filter((n) => n in KEYPOINTS)
  if (names.length < 4) return null
  const xs = new Set(names.map((n) => KEYPOINTS[n][0]))
  if (xs.size < 2) return null // all on one sideline → collinear
  try {
    return fitHomography(names.map((n) => pts[n]), names.map((n) => KEYPOINTS[n]))
  } catch {
    return null
  }
}

/** Mean reprojection error (image px) of keypoints under image→court H. */
export function reprojectionError(H: Mat3, pts: Record<string, Pt>): number {
  const Hi = invert(H)
  const names = Object.keys(pts)
  return names.reduce((s, n) => {
    const [x, y] = apply(Hi, KEYPOINTS[n])
    return s + Math.hypot(x - pts[n][0], y - pts[n][1])
  }, 0) / Math.max(names.length, 1)
}
