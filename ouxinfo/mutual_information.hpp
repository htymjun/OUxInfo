#pragma once
#include "nanoflann.hpp"
#include "point_cloud.hpp"
#include "adaptor.hpp"
#include <boost/math/special_functions/digamma.hpp>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <iostream> // for std::cerr, std::cout
#include <limits>
#include <stdexcept>
#include <string>
#include <cstring>
#include <cstdint>
#include <atomic>
#include <exception>
#include <omp.h>


using namespace nanoflann;
using boost::math::digamma;

template <typename T>
using my_kd_tree_t = ChebyshevKDTree<T, PointCloud, size_t>;


// k-NN estimators need k >= 1.  With fewer than k + 1 samples there is no k-th
// neighbour (the result buffer is never filled) and the estimators return NaN.
inline void check_knn_k(int k) {
  if (k < 1) throw std::invalid_argument("k must be >= 1");
}

// NaN breaks the strict weak ordering std::sort needs (out-of-bounds reads) and inf makes
// |x_i - x_i| NaN, so non-finite input is rejected.  The exponent-bit test is used because
// -Ofast (-ffinite-math-only) lets the compiler fold std::isfinite() to true.
inline void check_finite(const double* p, size_t n, const char* name) {
  for (size_t i = 0; i < n; i++) {
    uint64_t bits;
    std::memcpy(&bits, p + i, sizeof bits);
    if ((bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL)
      throw std::invalid_argument(std::string(name) + " contains NaN or inf");
  }
}

// A zero-dimensional point set has no kd-tree (nanoflann indexes an empty bounding box).
inline void check_dim(long long d, const char* name) {
  if (d < 1) throw std::invalid_argument(std::string(name) + " must have at least one column");
}

// Sets the OpenMP thread count for one call and restores the previous value afterwards,
// so that n_threads of a causal map does not leak into later calls.
struct OmpThreadGuard {
  int prev;
  explicit OmpThreadGuard(int n) : prev(omp_get_max_threads()) {
    if (n < 1) throw std::invalid_argument("n_threads must be >= 1");
    omp_set_num_threads(n);
  }
  ~OmpThreadGuard() { omp_set_num_threads(prev); }
  OmpThreadGuard(const OmpThreadGuard&) = delete;
  OmpThreadGuard& operator=(const OmpThreadGuard&) = delete;
};

// An exception escaping an OpenMP parallel region calls std::terminate and kills the
// Python process.  Wrap each iteration in run(); the first exception is stored, later
// iterations are skipped, and rethrow() (called after the region) raises it to Python,
// e.g. std::bad_alloc becomes MemoryError.
class OmpExceptionGuard {
  std::exception_ptr first_ = nullptr;
  std::atomic<bool>  failed_{false};
public:
  template <typename F>
  void run(F&& f) noexcept {
    if (failed_.load(std::memory_order_relaxed)) return;
    try {
      f();
    } catch (...) {
      #pragma omp critical(ouxinfo_omp_exception_guard)
      {
        if (!first_) first_ = std::current_exception();
      }
      failed_.store(true, std::memory_order_relaxed);
    }
  }
  void rethrow() const { if (first_) std::rethrow_exception(first_); }
};

// Delay embedding with m points spaced lag apart and prediction horizon tau needs the
// samples t - (m-1)*lag .. t + tau.  Returns the number of usable time steps
// N - tau - (m-1)*lag computed in 64 bits, so huge m, lag or tau cannot wrap around
// to a positive count (which would index far outside the input).  <= 0 = not enough data.
inline long long embedding_length(long long N, long long tau, long long m, long long lag) {
  return N - tau - (m - 1) * lag;   // m, lag, tau are ints >= 1: no 64-bit overflow
}

// The history block of m delays of a dim-dimensional variable is indexed with int.
inline void check_history_dim(long long m, long long dim) {
  if (m * dim > std::numeric_limits<int>::max())
    throw std::invalid_argument("m * dim is too large");
}


// ============================================================
// Theiler window
//
// Samples j with |j - i| <= thei are temporal neighbours of sample i and are excluded
// from every neighbour search and every radius count of point i (Theiler 1986).
// thei = 0 excludes only i itself, i.e. the ordinary estimators.
// ============================================================
inline void check_theiler(int thei) {
  if (thei < 0) throw std::invalid_argument("Thei must be non-negative");
}

inline bool in_theiler_window(size_t j, int i, int thei) {
  const long long d = (long long)j - (long long)i;
  return d <= thei && d >= -(long long)thei;
}

// The point in the middle of the series has the fewest admissible neighbours,
// N - (2*thei + 1); below k it has no k-th neighbour and the estimators return NaN.
inline bool theiler_too_few(long long N, int k, int thei) {
  return N < (long long)k + 2LL * thei + 1;
}

// Number of samples outside the Theiler window of sample i (the reference set of i).
inline int theiler_admissible(int i, int N, int thei) {
  const long long lo = std::max(0LL, (long long)i - thei);
  const long long hi = std::min((long long)N - 1, (long long)i + thei);
  return (int)(N - (hi - lo + 1));
}


// ============================================================
// Zero-allocation counting result set for nanoflann::findNeighbors
// Used for >1D marginals (1D marginals use SortedArray1D below).
// Counts points j outside the Theiler window of self (j != self for thei = 0)
// strictly inside the radius.
// ============================================================
template<typename T>
struct StrictRadiusCountSet {
  using DistanceType = T;
  T      radius;
  size_t self_idx;
  int    thei;
  size_t count = 0;
  StrictRadiusCountSet(T r, size_t s, int th = 0) : radius(r), self_idx(s), thei(th) {}
  void   init()            { count = 0; }
  bool   full()      const { return false; }
  bool   addPoint(T dist, size_t idx) {
    if (dist < radius && !in_theiler_window(idx, (int)self_idx, thei)) ++count;
    return true;
  }
  T    worstDist() const { return radius; }
  void sort()            {}  // required by nanoflann ResultSet interface
};


// ============================================================
// k-NN result set that skips the Theiler window of the query sample.
// worstDist() stays at +max until k admissible points are found, so the
// kd-tree pruning is exact for the admissible set.
// ============================================================
template<typename T>
struct TheilerKNNResultSet {
  using DistanceType = T;
  KNNResultSet<T> inner;
  int self, thei;
  TheilerKNNResultSet(size_t k, int s, int th) : inner(k), self(s), thei(th) {}
  void init(size_t* idx, T* dist) { inner.init(idx, dist); }
  bool full() const { return inner.full(); }
  bool addPoint(T dist, size_t idx) {
    if (in_theiler_window(idx, self, thei)) return true;
    return inner.addPoint(dist, idx);
  }
  T    worstDist() const { return inner.worstDist(); }
  void sort()            {}
};


// Distance from sample i (stored at query) to its k-th nearest neighbour outside the
// Theiler window.  idx/dist are work buffers of length >= k + 1.  For thei = 0 the
// ordinary search (k + 1 points including i itself) is used.
template<typename T, typename Tree>
T kth_neighbor_dist(const Tree& tree, const T* query, int i, int k, int thei,
                    size_t* idx, T* dist) {
  if (thei == 0) {
    KNNResultSet<T> rs(k + 1);
    rs.init(idx, dist);
    tree.findNeighbors(rs, query, SearchParameters(0, false));
    return dist[k];
  }
  TheilerKNNResultSet<T> rs(k, i, thei);
  rs.init(idx, dist);
  tree.findNeighbors(rs, query, SearchParameters(0, false));
  return dist[k - 1];
}


// ============================================================
// Sorted array for O(log N) 1D Chebyshev radius counting
//
// For 1D data the Chebyshev distance is |x_j - x_i|, which reduces
// to a range query on a sorted array.  This is ~5-10x faster than
// kd-tree traversal because it accesses memory sequentially.
// ============================================================
template<typename T>
struct SortedArray1D {
  std::vector<T>   vals;   // vals[j] = sorted value at position j
  std::vector<int> rank_;  // rank_[i] = position of original index i in vals

  void build(const T* data, int N) {
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b){ return data[a] < data[b]; });
    vals.resize(N);
    rank_.resize(N);
    for (int j = 0; j < N; j++) {
      vals[j]         = data[order[j]];
      rank_[order[j]] = j;
    }
  }

  // Index range [lo, hi) of the sorted values with |vals[j] - v| < eps.
  // The binary search uses v -/+ eps, which is rounded; the edges are then re-tested
  // in difference form so that the boundary point at distance exactly eps (the k-th
  // neighbour) is excluded, as in the KSG definition.
  void strictRange(T v, T eps, int& lo, int& hi) const {
    const int n = (int)vals.size();
    lo = (int)(std::upper_bound(vals.begin(), vals.end(), v - eps) - vals.begin());
    hi = (int)(std::lower_bound(vals.begin(), vals.end(), v + eps) - vals.begin());
    while (lo > 0 && std::abs(vals[lo-1] - v) < eps) --lo;
    while (lo < n && !(std::abs(vals[lo] - v) < eps)) ++lo;
    while (hi < n && std::abs(vals[hi] - v) < eps) ++hi;
    while (hi > lo && !(std::abs(vals[hi-1] - v) < eps)) --hi;
  }

  // Count points with |vals[j] - v| <= h (boundary included), excluding self.
  // Used by the KSG type-2 estimator, whose marginal counts include the boundary.
  int countLE(T v, T h, int self) const {
    const int n = (int)vals.size();
    int lo = (int)(std::lower_bound(vals.begin(), vals.end(), v - h) - vals.begin());
    int hi = (int)(std::upper_bound(vals.begin(), vals.end(), v + h) - vals.begin());
    while (lo > 0 && std::abs(vals[lo-1] - v) <= h) --lo;
    while (lo < n && !(std::abs(vals[lo] - v) <= h)) ++lo;
    while (hi < n && std::abs(vals[hi] - v) <= h) ++hi;
    while (hi > lo && !(std::abs(vals[hi-1] - v) <= h)) --hi;
    return hi - lo - 1;  // -1 excludes self
  }

  // Count points strictly within radius of v, excluding self (original index = self).
  int countStrict(T v, T eps, int self) const {
    int lo, hi;
    strictRange(v, eps, lo, hi);
    return hi - lo - 1;  // -1 excludes self
  }

  // Count with Theiler-window exclusion.
  // Subtract points j with |j - self| <= thei that happen to fall within the radius.
  int countTheiler(T v, T eps, int self, int thei, int N) const {
    int lo, hi;
    strictRange(v, eps, lo, hi);
    int cnt = hi - lo - 1;  // -1 excludes self
    // Scan the Theiler window and remove those inside the radius range
    int win_lo = std::max(0,   self - thei);
    int win_hi = std::min(N-1, self + thei);
    for (int j = win_lo; j <= win_hi; j++) {
      if (j == self) continue;
      int r = rank_[j];
      if (r >= lo && r < hi) --cnt;
    }
    return cnt;
  }

  // countStrict for thei = 0, countTheiler otherwise.
  int count(T v, T eps, int self, int thei) const {
    return thei == 0 ? countStrict(v, eps, self)
                     : countTheiler(v, eps, self, thei, (int)vals.size());
  }
};


// ============================================================
// mutual information
// ============================================================
template<typename T>
T mutual_info(T **X_ptr, T **Y_ptr, int k, int dx, int dy, int N) {
  if (N <= k) return std::numeric_limits<T>::quiet_NaN();
  T *X = *X_ptr;
  T *Y = *Y_ptr;
  int dxy = dx + dy;

  // --- Joint XY data ---
  std::vector<T> XY((size_t)N * dxy);
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < dx; j++) XY[(size_t)i*dxy+j]    = X[(size_t)i*dx+j];
    for (int j = 0; j < dy; j++) XY[(size_t)i*dxy+dx+j] = Y[(size_t)i*dy+j];
  }

  // --- Joint XY kd-tree (always needed) ---
  PointCloud cloud_XY;
  cloud_XY.N = N; cloud_XY.dim = dxy; cloud_XY.pts = XY.data();
  my_kd_tree_t<T> index_XY(dxy, cloud_XY, KDTreeSingleIndexAdaptorParams(10));

  // --- X marginal: sorted array for 1D, kd-tree for >1D ---
  SortedArray1D<T> sa_X;
  std::unique_ptr<my_kd_tree_t<T>> idx_X;
  PointCloud cloud_X;
  if (dx == 1) {
    sa_X.build(X, N);
  } else {
    cloud_X.N = N; cloud_X.dim = dx; cloud_X.pts = X;
    idx_X = std::make_unique<my_kd_tree_t<T>>(dx, cloud_X, KDTreeSingleIndexAdaptorParams(10));
  }

  // --- Y marginal: sorted array for 1D, kd-tree for >1D ---
  SortedArray1D<T> sa_Y;
  std::unique_ptr<my_kd_tree_t<T>> idx_Y;
  PointCloud cloud_Y;
  if (dy == 1) {
    sa_Y.build(Y, N);
  } else {
    cloud_Y.N = N; cloud_Y.dim = dy; cloud_Y.pts = Y;
    idx_Y = std::make_unique<my_kd_tree_t<T>>(dy, cloud_Y, KDTreeSingleIndexAdaptorParams(10));
  }

  T   sum_psi_nX = 0, sum_psi_nY = 0;
  int valid_pts  = 0;
  #pragma omp parallel reduction(+:sum_psi_nX, sum_psi_nY, valid_pts)
  {
  std::vector<size_t> ret_index(k+1);
  std::vector<T>      out_dist(k+1);
  #pragma omp for schedule(static)
  for (int i = 0; i < N; i++) {
    // --- XY space kNN (Chebyshev) ---
    KNNResultSet<T> resultSet(k+1);
    resultSet.init(ret_index.data(), out_dist.data());
    index_XY.findNeighbors(resultSet, &XY[(size_t)i*dxy], SearchParameters(0, false));
    T eps = out_dist[k];

    // --- X marginal radius count ---
    int cx;
    if (dx == 1) {
      cx = sa_X.countStrict(X[i], eps, i);
    } else {
      StrictRadiusCountSet<T> rs(eps, (size_t)i);
      idx_X->findNeighbors(rs, &X[(size_t)i*dx], SearchParameters(0, false));
      cx = (int)rs.count;
    }

    // --- Y marginal radius count ---
    int cy;
    if (dy == 1) {
      cy = sa_Y.countStrict(Y[i], eps, i);
    } else {
      StrictRadiusCountSet<T> rs(eps, (size_t)i);
      idx_Y->findNeighbors(rs, &Y[(size_t)i*dy], SearchParameters(0, false));
      cy = (int)rs.count;
    }

    // Every point contributes, including n_x = 0 or n_y = 0 (legitimate for k = 1);
    // only degenerate points with eps == 0 (duplicates) are skipped.
    if (eps > 0) {
      sum_psi_nX += digamma(cx + 1.0);
      sum_psi_nY += digamma(cy + 1.0);
      ++valid_pts;
    }
  }
  }
  T I = std::numeric_limits<T>::quiet_NaN();  // stays NaN if every point had eps == 0
  if (valid_pts > 0)
    I = digamma(k) - sum_psi_nX/valid_pts - sum_psi_nY/valid_pts + digamma(N);
  return I;
}


// ============================================================
// mutual information with Theiler window
// ============================================================
template<typename T>
T mutual_info_Thei(T **X_ptr, T **Y_ptr, int k, int dx, int dy, int N, int Thei) {
  // The point in the middle of the series has the fewest samples outside its window,
  // N - (2*Thei + 1); below k it has no k-th neighbour.
  if ((long long)N < (long long)k + 2LL * Thei + 1) return std::numeric_limits<T>::quiet_NaN();
  T *X = *X_ptr;
  T *Y = *Y_ptr;
  int dxy = dx + dy;

  // --- Joint XY data ---
  std::vector<T> XY((size_t)N * dxy);
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < dx; j++) XY[(size_t)i*dxy+j]    = X[(size_t)i*dx+j];
    for (int j = 0; j < dy; j++) XY[(size_t)i*dxy+dx+j] = Y[(size_t)i*dy+j];
  }

  // --- Joint XY kd-tree ---
  PointCloud cloud_XY;
  cloud_XY.N = N; cloud_XY.dim = dxy; cloud_XY.pts = XY.data();
  my_kd_tree_t<T> index_XY(dxy, cloud_XY, KDTreeSingleIndexAdaptorParams(10));

  // --- X marginal ---
  SortedArray1D<T> sa_X;
  std::unique_ptr<my_kd_tree_t<T>> idx_X;
  PointCloud cloud_X;
  if (dx == 1) {
    sa_X.build(X, N);
  } else {
    cloud_X.N = N; cloud_X.dim = dx; cloud_X.pts = X;
    idx_X = std::make_unique<my_kd_tree_t<T>>(dx, cloud_X, KDTreeSingleIndexAdaptorParams(10));
  }

  // --- Y marginal ---
  SortedArray1D<T> sa_Y;
  std::unique_ptr<my_kd_tree_t<T>> idx_Y;
  PointCloud cloud_Y;
  if (dy == 1) {
    sa_Y.build(Y, N);
  } else {
    cloud_Y.N = N; cloud_Y.dim = dy; cloud_Y.pts = Y;
    idx_Y = std::make_unique<my_kd_tree_t<T>>(dy, cloud_Y, KDTreeSingleIndexAdaptorParams(10));
  }

  size_t num_search = (size_t)(k + 2 * Thei + 1);  // <= N, so no overflow after the check above

  T   sum_psi_nX = 0, sum_psi_nY = 0, sum_psi_nN = 0;
  int valid_pts  = 0;
  #pragma omp parallel reduction(+:sum_psi_nX, sum_psi_nY, sum_psi_nN, valid_pts)
  {
  std::vector<size_t> ret_index(num_search);
  std::vector<T>      out_dist(num_search);
  #pragma omp for schedule(static)
  for (int i = 0; i < N; i++) {
    // --- valid sample count (excluding Theiler window) ---
    int window_start = std::max(0, i - Thei);
    int window_end   = std::min(i + Thei + 1, N);
    int nN_i = N - (window_end - window_start);

    // --- find k-th XY neighbor outside the Theiler window ---
    size_t num_results = index_XY.knnSearch(&XY[(size_t)i*dxy], num_search,
                                            ret_index.data(), out_dist.data());
    T eps = T(0);
    int valid_k_count = 0;
    for (size_t m = 0; m < num_results; m++) {
      if (std::abs((int)ret_index[m] - i) > Thei) {
        if (++valid_k_count == k) { eps = out_dist[m]; break; }
      }
    }

    // --- X marginal radius count ---
    int cx;
    if (dx == 1) {
      cx = sa_X.countTheiler(X[i], eps, i, Thei, N);
    } else {
      std::vector<nanoflann::ResultItem<size_t,T>> matches;
      idx_X->radiusSearch(&X[(size_t)i*dx], eps, matches, nanoflann::SearchParameters(0, false));
      cx = 0;
      for (const auto& m : matches)
        if (std::abs((int)m.first - i) > Thei && m.second < eps) ++cx;
    }

    // --- Y marginal radius count ---
    int cy;
    if (dy == 1) {
      cy = sa_Y.countTheiler(Y[i], eps, i, Thei, N);
    } else {
      std::vector<nanoflann::ResultItem<size_t,T>> matches;
      idx_Y->radiusSearch(&Y[(size_t)i*dy], eps, matches, nanoflann::SearchParameters(0, false));
      cy = 0;
      for (const auto& m : matches)
        if (std::abs((int)m.first - i) > Thei && m.second < eps) ++cy;
    }

    // Every point contributes, including n_x = 0 or n_y = 0 (legitimate for k = 1);
    // only degenerate points with eps == 0 (duplicates) are skipped.
    if (eps > 0) {
      sum_psi_nX += digamma(cx + 1.0);
      sum_psi_nY += digamma(cy + 1.0);
      sum_psi_nN += digamma(nN_i + 1.0);
      ++valid_pts;
    }
  }
  }
  T I = std::numeric_limits<T>::quiet_NaN();  // stays NaN if every point had eps == 0
  if (valid_pts > 0)
    I = digamma(k) - sum_psi_nX/valid_pts - sum_psi_nY/valid_pts + sum_psi_nN/valid_pts;
  return I;
}


// ============================================================
// conditional mutual information I(X;Y|Z)
// ============================================================
// thei > 0: samples within the Theiler window |j - i| <= thei are excluded from the
// k-NN search and from every count of point i.  The Frenzel-Pompe formula has no
// sample-size term, so nothing else changes.
template<typename T>
T conditional_mutual_info(T **x_ptr, T **y_ptr, T **z_ptr, int k, int dx, int dy, int dz, int N,
                          int thei = 0) {
  check_theiler(thei);
  if (theiler_too_few(N, k, thei)) return std::numeric_limits<T>::quiet_NaN();
  T *X = *x_ptr;
  T *Y = *y_ptr;
  T *Z = *z_ptr;
  int dxyz = dx + dy + dz; int dyz = dy + dz; int dxz = dx + dz;

  // --- Joint data XYZ, YZ, XZ ---
  std::vector<T> XYZ((size_t)N * dxyz), YZ((size_t)N * dyz), XZ((size_t)N * dxz);
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < dx; j++) XYZ[(size_t)i*dxyz+j]       = X[(size_t)i*dx+j];
    for (int j = 0; j < dy; j++) XYZ[(size_t)i*dxyz+dx+j]    = Y[(size_t)i*dy+j];
    for (int j = 0; j < dz; j++) XYZ[(size_t)i*dxyz+dx+dy+j] = Z[(size_t)i*dz+j];
    for (int j = 0; j < dy; j++) YZ[(size_t)i*dyz+j]          = Y[(size_t)i*dy+j];
    for (int j = 0; j < dz; j++) YZ[(size_t)i*dyz+dy+j]       = Z[(size_t)i*dz+j];
    for (int j = 0; j < dx; j++) XZ[(size_t)i*dxz+j]          = X[(size_t)i*dx+j];
    for (int j = 0; j < dz; j++) XZ[(size_t)i*dxz+dx+j]       = Z[(size_t)i*dz+j];
  }

  // --- XYZ kd-tree (always needed) ---
  PointCloud cloud_XYZ;
  cloud_XYZ.N = N; cloud_XYZ.dim = dxyz; cloud_XYZ.pts = XYZ.data();
  my_kd_tree_t<T> index_XYZ(dxyz, cloud_XYZ, KDTreeSingleIndexAdaptorParams(10));

  // --- Z marginal: sorted array for 1D, kd-tree for >1D ---
  SortedArray1D<T> sa_Z;
  std::unique_ptr<my_kd_tree_t<T>> idx_Z;
  PointCloud cloud_Z;
  if (dz == 1) {
    sa_Z.build(Z, N);
  } else {
    cloud_Z.N = N; cloud_Z.dim = dz; cloud_Z.pts = Z;
    idx_Z = std::make_unique<my_kd_tree_t<T>>(dz, cloud_Z, KDTreeSingleIndexAdaptorParams(10));
  }

  // --- YZ and XZ always use kd-trees (joint dimension > 1D in typical use) ---
  PointCloud cloud_YZ, cloud_XZ;
  cloud_YZ.N = N; cloud_YZ.dim = dyz; cloud_YZ.pts = YZ.data();
  cloud_XZ.N = N; cloud_XZ.dim = dxz; cloud_XZ.pts = XZ.data();
  my_kd_tree_t<T> index_YZ(dyz, cloud_YZ, KDTreeSingleIndexAdaptorParams(10));
  my_kd_tree_t<T> index_XZ(dxz, cloud_XZ, KDTreeSingleIndexAdaptorParams(10));

  T   sum_psi_nZ = 0, sum_psi_nXZ = 0, sum_psi_nYZ = 0;
  int valid_pts  = 0;
  #pragma omp parallel reduction(+:sum_psi_nZ, sum_psi_nXZ, sum_psi_nYZ, valid_pts)
  {
  std::vector<size_t> ret_index(k+1);
  std::vector<T>      out_dist(k+1);
  #pragma omp for schedule(static)
  for (int i = 0; i < N; i++) {
    // --- XYZ space kNN (Chebyshev), outside the Theiler window ---
    T eps = kth_neighbor_dist(index_XYZ, &XYZ[(size_t)i*dxyz], i, k, thei,
                              ret_index.data(), out_dist.data());

    // --- Z marginal radius count ---
    int cz;
    if (dz == 1) {
      cz = sa_Z.count(Z[i], eps, i, thei);
    } else {
      StrictRadiusCountSet<T> rs(eps, (size_t)i, thei);
      idx_Z->findNeighbors(rs, &Z[(size_t)i*dz], SearchParameters(0, false));
      cz = (int)rs.count;
    }

    // --- YZ and XZ radius counts ---
    StrictRadiusCountSet<T> rs_YZ(eps, (size_t)i, thei), rs_XZ(eps, (size_t)i, thei);
    index_YZ.findNeighbors(rs_YZ, &YZ[(size_t)i*dyz], SearchParameters(0, false));
    index_XZ.findNeighbors(rs_XZ, &XZ[(size_t)i*dxz], SearchParameters(0, false));
    int cyz = (int)rs_YZ.count, cxz = (int)rs_XZ.count;

    if (eps > 0) {
      sum_psi_nZ  += digamma(cz  + 1.0);
      sum_psi_nYZ += digamma(cyz + 1.0);
      sum_psi_nXZ += digamma(cxz + 1.0);
      ++valid_pts;
    }
  }
  }
  T I = std::numeric_limits<T>::quiet_NaN();  // stays NaN if every point had eps == 0
  if (valid_pts > 0)
    I = digamma(k) + sum_psi_nZ/valid_pts - sum_psi_nXZ/valid_pts - sum_psi_nYZ/valid_pts;
  return I;
}


// ============================================================
// Symmetric eigendecomposition by the cyclic Jacobi method (small d x d matrices).
// A (row-major, overwritten) and V (row-major, columns = eigenvectors) have d*d entries.
// ============================================================
template<typename T>
void jacobi_eigenvectors(T* A, T* V, int d) {
  for (int i = 0; i < d; i++)
    for (int j = 0; j < d; j++) V[i*d+j] = (i == j) ? T(1) : T(0);
  T scale = 0;
  for (int i = 0; i < d*d; i++) scale += A[i]*A[i];
  if (!(scale > 0)) return;
  for (int sweep = 0; sweep < 60; sweep++) {
    T off = 0;
    for (int p = 0; p < d; p++)
      for (int q = p+1; q < d; q++) off += A[p*d+q]*A[p*d+q];
    if (off <= T(1e-30) * scale) break;
    for (int p = 0; p < d; p++) {
      for (int q = p+1; q < d; q++) {
        const T apq = A[p*d+q];
        if (apq == T(0)) continue;
        const T theta = (A[q*d+q] - A[p*d+p]) / (2*apq);
        const T t = (theta >= 0 ? T(1) : T(-1)) / (std::abs(theta) + std::sqrt(theta*theta + 1));
        const T c = 1 / std::sqrt(t*t + 1), s = t*c;
        for (int r = 0; r < d; r++) {           // A <- A J  (columns p, q)
          const T arp = A[r*d+p], arq = A[r*d+q];
          A[r*d+p] = c*arp - s*arq;
          A[r*d+q] = s*arp + c*arq;
        }
        for (int r = 0; r < d; r++) {           // A <- J^T A  (rows p, q)
          const T apr = A[p*d+r], aqr = A[q*d+r];
          A[p*d+r] = c*apr - s*aqr;
          A[q*d+r] = s*apr + c*aqr;
        }
        for (int r = 0; r < d; r++) {           // V <- V J
          const T vrp = V[r*d+p], vrq = V[r*d+q];
          V[r*d+p] = c*vrp - s*vrq;
          V[r*d+q] = s*vrp + c*vrq;
        }
      }
    }
  }
}


// ============================================================
// Mutual information (total correlation) with the Local Nonuniformity Correction
// (Gao, Ver Steeg & Galstyan, AISTATS 2015, Algorithm 1).
//
// X is (N, d), row-major; every column is one scalar variable and the estimate is
// I(x_1 : ... : x_d) = sum_j H(x_j) - H(x).
//
// Base estimator: KSG type 2 (Eq. 15),
//   I_KSG = (d-1) psi(N) + psi(k) - (d-1)/k - < sum_j psi(n_j(i)) >,
// with h_j(i) the largest |x_mj - x_ij| over the k nearest neighbours m of i (Chebyshev)
// and n_j(i) the number of samples m != i with |x_mj - x_ij| <= h_j(i).
//
// Correction (Eq. 17): PCA of the k neighbour offsets about x_i (mean set to x_i);
// V_bar(i) = prod_l max_m |(x_m - x_i) . v_l|, V(i) = prod_j h_j(i) (both half widths).
// LNC_i = log(V_bar/V) if V_bar/V < alpha, else 0;  I_LNC = I_KSG - < LNC_i >.
// alpha = 0 switches the correction off (I_LNC = I_KSG).
//
// Points whose k-th neighbour distance is 0 (duplicates) are left out of the averages.
// Points with a zero half width or a zero PCA width are not corrected.
// ksg_out (KSG estimate) and frac_out (fraction of averaged points that were corrected)
// may be null.
// ============================================================
template<typename T>
T mutual_info_lnc(const T* X, int N, int d, int k, T alpha, T* ksg_out = nullptr,
                  T* frac_out = nullptr) {
  const T nan = std::numeric_limits<T>::quiet_NaN();
  if (ksg_out) *ksg_out = nan;
  if (frac_out) *frac_out = nan;
  if (N <= k) return nan;

  PointCloud cloud;
  cloud.N = N; cloud.dim = d; cloud.pts = const_cast<T*>(X);
  my_kd_tree_t<T> index(d, cloud, KDTreeSingleIndexAdaptorParams(10));

  std::vector<SortedArray1D<T>> marg(d);
  {
    std::vector<T> col(N);
    for (int j = 0; j < d; j++) {
      for (int i = 0; i < N; i++) col[i] = X[(size_t)i*d + j];
      marg[j].build(col.data(), N);
    }
  }
  const bool use_alpha = alpha > 0;
  const T log_alpha = use_alpha ? std::log(alpha) : T(0);

  T sum_psi = 0, sum_lnc = 0;
  long long valid = 0, corrected = 0;
  OmpExceptionGuard guard;
  #pragma omp parallel reduction(+:sum_psi, sum_lnc, valid, corrected)
  {
  std::vector<size_t> nn_idx(k + 1);
  std::vector<T>      nn_dist(k + 1);
  std::vector<T>      P((size_t)k * d), C((size_t)d * d), V((size_t)d * d), h(d);
  #pragma omp for schedule(static)
  for (int i = 0; i < N; i++) {
    guard.run([&] {
      KNNResultSet<T> rs(k + 1);
      rs.init(nn_idx.data(), nn_dist.data());
      index.findNeighbors(rs, &X[(size_t)i*d], SearchParameters(0, false));
      if (!(nn_dist[k] > 0)) return;   // k or more duplicates of x_i

      // k neighbours other than i (i is normally first, but duplicates may reorder)
      const T* xi = &X[(size_t)i*d];
      int m = 0;
      for (int r = 0; r <= k && m < k; r++) {
        if (nn_idx[r] == (size_t)i) continue;
        const T* xm = &X[nn_idx[r]*d];
        for (int j = 0; j < d; j++) P[(size_t)m*d + j] = xm[j] - xi[j];
        ++m;
      }

      // KSG type-2 marginal counts
      T psi_i = 0;
      bool box_ok = true;
      for (int j = 0; j < d; j++) {
        T hj = 0;
        for (int r = 0; r < k; r++) hj = std::max(hj, std::abs(P[(size_t)r*d + j]));
        h[j] = hj;
        if (!(hj > 0)) box_ok = false;
        psi_i += digamma(T(marg[j].countLE(xi[j], hj, i)));
      }
      sum_psi += psi_i;
      ++valid;
      if (!use_alpha || !box_ok) return;

      // local PCA about x_i
      for (int a = 0; a < d; a++)
        for (int b = a; b < d; b++) {
          T s = 0;
          for (int r = 0; r < k; r++) s += P[(size_t)r*d + a] * P[(size_t)r*d + b];
          C[a*d + b] = C[b*d + a] = s;
        }
      jacobi_eigenvectors(C.data(), V.data(), d);
      T log_ratio = 0;
      for (int l = 0; l < d; l++) {
        T w = 0;
        for (int r = 0; r < k; r++) {
          T proj = 0;
          for (int j = 0; j < d; j++) proj += P[(size_t)r*d + j] * V[j*d + l];
          w = std::max(w, std::abs(proj));
        }
        if (!(w > 0)) return;          // degenerate neighbourhood: no correction
        log_ratio += std::log(w) - std::log(h[l]);
      }
      if (log_ratio < log_alpha) {
        sum_lnc += log_ratio;
        ++corrected;
      }
    });
  }
  }
  guard.rethrow();
  if (valid == 0) return nan;
  const T I_ksg = (d - 1) * digamma(T(N)) + digamma(T(k)) - T(d - 1) / k - sum_psi / valid;
  if (ksg_out) *ksg_out = I_ksg;
  if (frac_out) *frac_out = T(corrected) / valid;
  return I_ksg - sum_lnc / valid;
}
