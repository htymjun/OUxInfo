#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <vector>
#include <random>
#include <numeric>
#include <algorithm>
#include <stdexcept>
#include <omp.h>
#include "shannon_entropy.hpp"
#include "kullback_leibler_divergence.hpp"
#include "mutual_information.hpp"
#include "information_flow.cpp"


namespace py = pybind11;


double shannon_entropy_wrapper(py::array_t<double, py::array::c_style> x_obj, int k=5){
  /*
  Parameters
  ----------
  x : ndarray (N, dim)
  k : int, optional
      Number of nearest neighbors.
  Returns
  -------
  double
    Shannon entropy.
  */
  check_knn_k(k);
  py::buffer_info info = x_obj.request();
  if (info.ndim != 2) {
    throw std::runtime_error("Input dimension must be 2");
  }
  if (info.itemsize != sizeof(double)) {
    throw std::runtime_error("Expected float64");
  }
  check_samples(info, "X");
  double *x = static_cast<double*>(info.ptr);
  int N = static_cast<int>(info.shape[0]);
  int d = static_cast<int>(info.shape[1]);
  return shannon_entropy(&x, k, d, N);
}


double KL_div_wrapper(py::array_t<double, py::array::c_style> x_obj, 
                      py::array_t<double, py::array::c_style> y_obj, int k=5){
  /*
  Parameters
  ----------
  x : ndarray (N, dim)
  y : ndarray (N, dim)
  k : int, optional
      Number of nearest neighbors.
  Returns
  -------
  double
    KL divergence.
  */
  check_knn_k(k);
  py::buffer_info info_x = x_obj.request();
  py::buffer_info info_y = y_obj.request();
  if (info_x.ndim != 2 || info_y.ndim != 2) {
    throw std::runtime_error("Input dimension must be 2");
  }
  if (info_x.itemsize != sizeof(double) || info_y.itemsize != sizeof(double)) {
    throw std::runtime_error("Expected float64");
  }
  check_samples(info_x, "X");
  check_samples(info_y, "Y");
  double *x = static_cast<double*>(info_x.ptr);
  double *y = static_cast<double*>(info_y.ptr);
  int N = static_cast<int>(info_x.shape[0]);
  int M = static_cast<int>(info_y.shape[0]);
  int d = static_cast<int>(info_x.shape[1]);
  if (info_y.shape[1] != d) {
    throw std::runtime_error("X and Y must have the same dimension");
  }
  return KL_div(&x, &y, k, d, N, M);
}


double mutual_info_wrapper(py::array_t<double, py::array::c_style> x_obj, 
                           py::array_t<double, py::array::c_style> y_obj, int k=5, int Thei=0){
  /*
  Parameters
  ----------
  x    : ndarray (N, dim)
  y    : ndarray (N, dim)
  k    : int, optional
         Number of nearest neighbors.
  Thei : int, optional
         Length of Theiler window.
  Returns
  -------
  double
    mutual information.
  */
  check_knn_k(k);
  py::buffer_info info_x = x_obj.request();
  py::buffer_info info_y = y_obj.request();
  if (info_x.ndim != 2 || info_y.ndim != 2) {
    throw std::runtime_error("Input dimension must be 2");
  }
  if (info_x.itemsize != sizeof(double) || info_y.itemsize != sizeof(double)) {
    throw std::runtime_error("Expected float64");
  }
  check_samples(info_x, "X");
  check_samples(info_y, "Y");
  double *x = static_cast<double*>(info_x.ptr);
  double *y = static_cast<double*>(info_y.ptr);
  int N = static_cast<int>(info_x.shape[0]);
  int M = static_cast<int>(info_y.shape[0]);
  if (N != M) {
    throw std::runtime_error("Input argument must be the same length");
  }
  int dx = static_cast<int>(info_x.shape[1]);
  int dy = static_cast<int>(info_y.shape[1]);
  double I;
  if (Thei < 0) {
    throw std::invalid_argument("Thei must be non-negative");
  }
  if (Thei == 0) {
    I = mutual_info(&x, &y, k, dx, dy, N);
  }
  else { 
    I = mutual_info_Thei(&x, &y, k, dx, dy, N, Thei);
  }
  return I;
}


double conditional_mutual_info_wrapper(py::array_t<double, py::array::c_style> x_obj,
                                       py::array_t<double, py::array::c_style> y_obj,
                                       py::array_t<double, py::array::c_style> z_obj, int k=5){
  /*
  Parameters
  ----------
  x : ndarray (N, dim)
  y : ndarray (N, dim)
  z : ndarray (N, dim)
  k : int, optional
      Number of nearest neighbors.
  Returns
  -------
  double
    conditional mutual information.
  */
  check_knn_k(k);
  py::buffer_info info_x = x_obj.request();
  py::buffer_info info_y = y_obj.request();
  py::buffer_info info_z = z_obj.request();
  if (info_x.ndim != 2 || info_y.ndim != 2 || info_z.ndim != 2) {
    throw std::runtime_error("Input dimension must be 2");
  }
  if (info_x.itemsize != sizeof(double) || info_y.itemsize != sizeof(double) || info_z.itemsize != sizeof(double)) {
    throw std::runtime_error("Expected float64");
  }
  check_samples(info_x, "X");
  check_samples(info_y, "Y");
  double *x = static_cast<double*>(info_x.ptr);
  double *y = static_cast<double*>(info_y.ptr);
  check_samples(info_z, "Z");
  double *z = static_cast<double*>(info_z.ptr);
  int Nx = static_cast<int>(info_x.shape[0]);
  int Ny = static_cast<int>(info_y.shape[0]);
  int Nz = static_cast<int>(info_z.shape[0]);
  if (Nx != Ny || Ny != Nz || Nz != Nx) {
    throw std::runtime_error("Input argument must be the same length");
  }
  int dx = static_cast<int>(info_x.shape[1]);
  int dy = static_cast<int>(info_y.shape[1]);
  int dz = static_cast<int>(info_z.shape[1]);
  double I;
  I = conditional_mutual_info(&x, &y, &z, k, dx, dy, dz, Nx);
  return I;
}


py::object mutual_info_lnc_wrapper(py::array_t<double, py::array::c_style> x_obj, double alpha,
                                   int k=5, bool return_parts=false){
  check_knn_k(k);
  py::buffer_info info = x_obj.request();
  if (info.ndim != 2) {
    throw std::runtime_error("Input dimension must be 2");
  }
  if (info.itemsize != sizeof(double)) {
    throw std::runtime_error("Expected float64");
  }
  check_samples(info, "X");
  const int N = static_cast<int>(info.shape[0]);
  const int d = static_cast<int>(info.shape[1]);
  if (d < 2) {
    throw std::invalid_argument("X must have at least two columns (one per variable)");
  }
  if (k < d) {
    throw std::invalid_argument("k must be >= the number of columns of X "
                                "(the PCA rectangle of k < d points has zero volume)");
  }
  check_finite(&alpha, 1, "alpha");   // NaN compares true under -Ofast
  if (!(alpha >= 0.0) || !(alpha <= 1.0)) {
    throw std::invalid_argument("alpha must be in [0, 1]");
  }
  const double* x = static_cast<const double*>(info.ptr);
  double ksg, frac, I;
  {
    py::gil_scoped_release release;
    I = mutual_info_lnc(x, N, d, k, alpha, &ksg, &frac);
  }
  if (return_parts) return py::make_tuple(I, ksg, frac);
  return py::float_(I);
}


double transfer_entropy_wrapper(py::array_t<double, py::array::c_style> x_obj, 
                                py::array_t<double, py::array::c_style> y_obj,
                                int tau=1, int m=1, int lag=1, double dt=1.e0, int k=5, int trial=0,
                                int seed=-1, int Thei=0){
  /*
  Parameters
  ----------
  x     : ndarray (N, dim)
  y     : ndarray (N, dim)
  tau   : int, optional
          Length of time delay
  m     : int, optional
          Embedding dimension for y
  lag   : int, optional
          Time lag for embedding
  dt    : double, optional
          Physical time step between samples (rates are divided by tau * dt)
  k     : int, optional
          Number of nearest neighbors.
  trial : int, optional
          The number of trials for surrogate analysis.
  seed  : int, optional
          Seed of the surrogate shuffles; negative = random.
  Thei  : int, optional
          Half-width of the Theiler window (in samples).
  Returns
  -------
  double
    transfer entropy.
  */
  check_knn_k(k);
  check_theiler(Thei);
  py::buffer_info info_x = x_obj.request();
  py::buffer_info info_y = y_obj.request();
  if (info_x.ndim != 2 || info_y.ndim != 2) {
    throw std::runtime_error("Input dimension must be 2");
  }
  if (info_x.itemsize != sizeof(double) || info_y.itemsize != sizeof(double)) {
    throw std::runtime_error("Expected float64");
  }
  check_samples(info_x, "X");
  check_samples(info_y, "Y");
  double *x = static_cast<double*>(info_x.ptr);
  double *y = static_cast<double*>(info_y.ptr);
  int N = static_cast<int>(info_x.shape[0]);
  int M = static_cast<int>(info_y.shape[0]);
  if (N != M) {
    throw std::runtime_error("Input argument must be the same length");
  }
  int dx = static_cast<int>(info_x.shape[1]);
  int dy = static_cast<int>(info_y.shape[1]);
  if (tau < 1 || m < 1 || lag < 1) {
    throw std::invalid_argument("tau must be >= 1, m >= 1 and lag >= 1");
  }
  // 64-bit: (m-1)*lag and N-tau-i_start overflow int for huge m, lag or tau
  if (embedding_length(N, tau, m, lag) <= 0) {
    throw std::runtime_error("Not enough data points for the given tau, m, and lag.");
  }
  check_history_dim(m, dy);
  int i_start = (m - 1) * lag;   // < N now, so these fit in int
  int Nt = N - tau - i_start;
  // Y history
  int dy_past = m * dy;
  std::vector<double> y_past_data((size_t)Nt * dy_past);
  double *y_past = y_past_data.data();
  for (int i = 0; i < Nt; ++i) {
    int current_time = i_start + i;
    for (int j = 0; j < m; ++j) {
      int past_time = current_time - j * lag;
      std::copy(y + (size_t)past_time * dy,
                y + (size_t)past_time * dy + dy,
                y_past + (size_t)i * dy_past + j * dy);
    }
  }
  // offset x & z
  double *x_valid = x + (size_t)i_start * dx;
  double *z_valid = y + (size_t)(i_start + tau) * dy;
  double TE  = conditional_mutual_info(&x_valid, &z_valid, &y_past, k, dx, dy, dy_past, Nt, Thei); // I(X^n;Y^{n+tau}|Y^n)
  double TEs = 0.e0;
  if (trial > 0) {
    std::vector<int> idx(Nt);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 g(seed >= 0 ? static_cast<unsigned>(seed) : std::random_device{}());
    std::vector<double> xs_data((size_t)Nt * dx);
    for (int itr = 0; itr < trial; itr++) {
      std::shuffle(idx.begin(), idx.end(), g);
      for (int i = 0; i < Nt; ++i) {
        size_t original_idx = idx[i];
        std::copy(x_valid + (original_idx * dx),
                  x_valid + (original_idx * dx) + dx,
                  xs_data.begin() + ((size_t)i * dx));
      }
      double *xs_ptr = xs_data.data();
      TEs += conditional_mutual_info(&xs_ptr, &z_valid, &y_past, k, dx, dy, dy_past, Nt, Thei); // I(Xs^n:Y^{n+tau}|Y^n)
    }
    TEs /= static_cast<double>(trial);
  }
  return (TE - TEs) / (tau * dt);
}


double information_flow_wrapper(py::array_t<double, py::array::c_style> x_obj, 
                                py::array_t<double, py::array::c_style> y_obj,
                                int tau=1, double dt=1.e0, int k=5, py::object z_obj=py::none(),
                                int Thei=0){
  /*
  Parameters
  ----------
  x   : ndarray (N, dim)
  y   : ndarray (N, dim)
  tau : int, optional
        Length of time delay
  dt  : double, optional
        Physical time step between samples (rates are divided by tau * dt)
  k   : int, optional
        Number of nearest neighbors.
  z   : ndarray (N, dim), optional
        Conditioning variable (conditional information flow).
  Thei: int, optional
        Half-width of the Theiler window (in samples).
  Returns
  -------
  double
    information flow.
  */
  check_knn_k(k);
  check_theiler(Thei);
  py::buffer_info info_x = x_obj.request();
  py::buffer_info info_y = y_obj.request();
  if (info_x.ndim != 2 || info_y.ndim != 2) {
    throw std::runtime_error("Input dimension must be 2");
  }
  if (info_x.itemsize != sizeof(double) || info_y.itemsize != sizeof(double)) {
    throw std::runtime_error("Expected float64");
  }
  check_samples(info_x, "X");
  check_samples(info_y, "Y");
  double *x = static_cast<double*>(info_x.ptr);
  double *y = static_cast<double*>(info_y.ptr);
  int N = static_cast<int>(info_x.shape[0]);
  int M = static_cast<int>(info_y.shape[0]);
  if (N != M) {
    throw std::runtime_error("Input argument must be the same length");
  }
  int dx = static_cast<int>(info_x.shape[1]);
  int dy = static_cast<int>(info_y.shape[1]);
  if (tau < 1) {
    throw std::invalid_argument("tau must be >= 1");  // the rate is divided by tau * dt
  }
  if (z_obj.is_none()) {
    return information_flow<double>(x, y, tau, dt, k, dx, dy, N, Thei);
  }
  auto z_arr = z_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
  py::buffer_info info_z = z_arr.request();
  if (info_z.ndim != 2) {
    throw std::runtime_error("Input dimension must be 2");
  }
  if (info_z.shape[0] != N) {
    throw std::runtime_error("Input argument must be the same length");
  }
  check_samples(info_z, "Z");
  const double *z = static_cast<const double*>(info_z.ptr);
  int dz = static_cast<int>(info_z.shape[1]);
  return conditional_information_flow<double>(x, y, z, tau, dt, k, dx, dy, dz, N, Thei);
}


py::array_t<double> transfer_entropy_causal_map_wrapper(
  py::array_t<double, py::array::c_style> X_obj,
  py::array_t<int,    py::array::c_style> tau_obj,
  int m=1, int lag=1, double dt=1.e0, int k=5, int trial=0, int n_threads=1, int seed=1234,
  int Thei=0){
  /*
  Parameters
  ----------
  X         : ndarray (N, Nt) or (N, Nt, dim)
  tau       : ndarray (N)
              Length of time delay
  m         : int, optional
              Embedding dimension for y
  lag       : int, optional
              Time lag for embedding
  dt        : double, optional
              Physical time step between samples (rates are divided by tau * dt)
  k         : int, optional
              Number of nearest neighbors.
  trial     : int, optional
              The number of trials for surrogate analysis.
  n_threads : int, optional
              The number of threads used for OpenMP.
  seed      : int, optional
              Seed of the surrogate shuffles (combined with the pair index).
  Thei      : int, optional
              Half-width of the Theiler window (in samples).
  Returns
  -------
  double
    transfer entropy causal map.
  */
  check_knn_k(k);
  check_theiler(Thei);
  py::buffer_info info     = X_obj.request();
  py::buffer_info info_tau = tau_obj.request();
  // error messages
  if (info.ndim != 2 && info.ndim != 3)
    throw std::runtime_error("X must be 2D (N, Nt) or 3D (N, Nt, dx)");
  if (info_tau.ndim != 1)
    throw std::runtime_error("tau must be 1D (N)");
  if (info.itemsize != sizeof(double))
    throw std::runtime_error("X must be float64");
  if (info_tau.itemsize != sizeof(int))
    throw std::runtime_error("tau must be int32");
  // main
  int N  = static_cast<int>(info.shape[0]);
  int Nt = static_cast<int>(info.shape[1]);
  int dx = (info.ndim == 3) ? static_cast<int>(info.shape[2]) : 1;
  if (info_tau.shape[0] != N)
    throw std::runtime_error("tau length must equal N");
  if (m < 1 || lag < 1)
    throw std::invalid_argument("m must be >= 1 and lag >= 1");
  if (info.ndim == 3) check_dim(info.shape[2], "X");
  check_finite(static_cast<const double*>(info.ptr), (size_t)info.size, "X");
  // pointer
  double *X = static_cast<double*>(info.ptr);
  int *tau_arr = static_cast<int*>(info_tau.ptr);
  for (int i = 0; i < N; i++)
    if (tau_arr[i] < 1)
      throw std::invalid_argument("tau must be >= 1");
  py::array_t<double> TE_map({N,N});
  py::buffer_info info_out = TE_map.request();
  double *TE = static_cast<double*>(info_out.ptr);
  // History.  Pairs whose embedding does not fit in Nt samples are NaN; the
  // lengths are computed in 64 bits so huge m, lag or tau cannot wrap around.
  int min_tau = std::numeric_limits<int>::max();
  for (int i = 0; i < N; i++) min_tau = std::min(min_tau, tau_arr[i]);
  long long max_Neff = (N > 0) ? embedding_length(Nt, min_tau, m, lag) : 0;
  if (max_Neff <= 0) {   // no pair has enough data (and m may be absurdly large)
    std::fill(TE, TE + (size_t)N * N, std::numeric_limits<double>::quiet_NaN());
    return TE_map;
  }
  check_history_dim(m, dx);
  int dx_past = m * dx;
  int i_start = (m-1) * lag;   // < Nt now, so these fit in int
  // main loop
  OmpThreadGuard omp_guard(n_threads);
  // Per-thread work buffers, sized for the longest pair and allocated here, outside
  // the parallel region, so that std::bad_alloc reaches Python as MemoryError.
  const int n_bufs = omp_get_max_threads();
  std::vector<std::vector<double>> xj_past_bufs(n_bufs), xs_bufs(n_bufs);
  std::vector<std::vector<int>>    idx_bufs(n_bufs);
  for (int b = 0; b < n_bufs; b++) {
    xj_past_bufs[b].resize((size_t)max_Neff * dx_past);
    if (trial > 0) {
      xs_bufs[b].resize((size_t)max_Neff * dx);
      idx_bufs[b].resize((size_t)max_Neff);
    }
  }
  OmpExceptionGuard omp_exc;
  #pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    std::vector<double>& xj_past_data = xj_past_bufs[tid];
    std::vector<double>& xs_data      = xs_bufs[tid];
    std::vector<int>&    idx          = idx_bufs[tid];
    #pragma omp for schedule(dynamic)
    for (int j = 0; j < N; j++) omp_exc.run([&] {
      double *xj = X + (size_t)j * Nt * dx;
      for (int i = 0; i < N; i++) {
        size_t ji = (size_t)j * N + i;
        if (i == j) {
          TE[ji] = std::numeric_limits<double>::quiet_NaN();
          continue;
        }
        int tau = tau_arr[i];
        long long Neff_ll = embedding_length(Nt, tau, m, lag);
        if (Neff_ll <= 0) {
          TE[ji] = std::numeric_limits<double>::quiet_NaN();
          continue;
        }
        int Neff = static_cast<int>(Neff_ll);   // <= max_Neff
        // Target History
        double *xj_past = xj_past_data.data();
        for (int n = 0; n < Neff; ++n) {
          int current_time = i_start + n;
          for (int m_idx = 0; m_idx < m; ++m_idx) {
            int past_time = current_time - m_idx * lag;
            std::copy(xj + (size_t)past_time * dx,
                      xj + (size_t)past_time * dx + dx,
                      xj_past + (size_t)n * dx_past + m_idx * dx);
          }
        }
        // offset
        double *xi = X + (size_t)i * Nt * dx;
        double *xi_valid = xi + (size_t)i_start * dx;
        double *z_valid  = xj + (size_t)(i_start + tau) * dx;
        // I(X^n;Y^{n+tau}|Y^past)
        double TE_val = conditional_mutual_info(&xi_valid, &z_valid, &xj_past, k, dx, dx, dx_past, Neff, Thei);
        double TEs = 0.0;
        if (trial > 0) {
          // seeded per pair, so the result does not depend on thread scheduling
          std::seed_seq seq{static_cast<unsigned>(seed), static_cast<unsigned>(j), static_cast<unsigned>(i)};
          std::mt19937 rng(seq);
          std::iota(idx.begin(), idx.begin() + Neff, 0);
          for (int itr = 0; itr < trial; ++itr) {
            std::shuffle(idx.begin(), idx.begin() + Neff, rng);
            for (int t = 0; t < Neff; ++t) {
              size_t original_idx = idx[t];
              std::copy(xi_valid + (original_idx * dx),
                        xi_valid + (original_idx * dx) + dx,
                        xs_data.begin() + ((size_t)t * dx));
            }
            double *xs_ptr = xs_data.data();
            // I(X^n;Y^{n+tau}|Y^past)
            TEs += conditional_mutual_info(&xs_ptr, &z_valid, &xj_past, k, dx, dx, dx_past, Neff, Thei);
          }
          TEs /= static_cast<double>(trial);
        }
        TE[ji] = (TE_val - TEs) / (tau * dt);
      }
    });
  }
  omp_exc.rethrow();
  return TE_map;
}



// ============================================================
// pybind11 module
//
// mod_gil_not_used: on a free-threaded interpreter (python3.13t, 3.14t)
// importing _core keeps the GIL disabled. This is safe because the module
// has no mutable global state: every call works on its own buffers, the
// k-d trees and sorted arrays are local to the call, OpenMP thread counts
// (OmpThreadGuard) are per calling thread, and no Python object is touched
// inside an OpenMP region. On a regular (GIL) interpreter it has no effect.
// ============================================================
PYBIND11_MODULE(_core, m, py::mod_gil_not_used()) {
  m.doc() = "High-performance Shannon entropy and information-theoretic estimators (C++ backend).";

  py::options options;
  options.disable_function_signatures();

  m.def("shannon_entropy", &shannon_entropy_wrapper,
        py::arg("X"), py::arg("k")=5,
        R"doc(Compute Shannon entropy using the Kozachenko-Leonenko estimator.

Parameters
----------
X : ndarray of shape (N, dim)
    Input data. Must be float64.
k : int, optional
    Number of nearest neighbors. Default 5.

Returns
-------
value : float
    Shannon entropy in nats. NaN if N <= k (no k-th neighbor).
    Points whose k-th neighbor distance is 0 (k or more duplicates) are
    left out of the average; NaN if no point is left. Ties (quantized or
    clipped data) bias the estimate even when no point is left out; add
    low-amplitude noise to such data (Kraskov et al. 2004).

Notes
-----
Uses the Kozachenko-Leonenko k-NN estimator with Chebyshev metric.
See: Kozachenko & Leonenko (1987), Kraskov et al. (2004).
)doc");
  m.def("KL_div", &KL_div_wrapper,
        py::arg("X"), py::arg("Y"), py::arg("k")=5,
        R"doc(Compute Kullback-Leibler divergence using the Pérez-Cruz estimator.

Parameters
----------
X : ndarray of shape (N, dim)
    Samples from distribution X. Must be float64.
Y : ndarray of shape (M, dim)
    Samples from distribution Y. Must be float64.
k : int, optional
    Number of nearest neighbors. Default 5.

Returns
-------
value : float
    KL divergence D_KL(X || Y) in nats. NaN if N <= k or M < k.
    The estimate is not clipped at 0 and can be slightly negative.
    Points with a zero neighbor distance in X or Y are left out of the
    average; NaN if no point is left. Ties bias the estimate; add
    low-amplitude noise to quantized data.

Notes
-----
Uses the k-NN estimator of Pérez-Cruz (2008).
)doc");
  m.def("mutual_info", &mutual_info_wrapper,
        py::arg("X"), py::arg("Y"), py::arg("k")=5, py::arg("Thei")=0,
        R"doc(Compute mutual information using the Kraskov-Stögbauer-Grassberger (KSG) estimator.

Parameters
----------
X : ndarray of shape (N, dim_x)
    First dataset. Must be float64.
Y : ndarray of shape (N, dim_y)
    Second dataset. Must be float64.
k : int, optional
    Number of nearest neighbors. Default 5.
Thei : int, optional
    Length of Theiler window to exclude temporal neighbors. Default 0.

Returns
-------
value : float
    Mutual information I(X; Y) in nats.
    Points whose k-th neighbor distance is 0 (k or more duplicates) are
    left out of the average; NaN if no point is left. Ties (quantized or
    clipped data) bias the estimate even when no point is left out; add
    low-amplitude noise to such data (Kraskov et al. 2004).
    NaN if N <= k, or with a Theiler
    window if N < k + 2 * Thei + 1 (some points then have fewer than k
    admissible neighbors).

Notes
-----
Uses KSG estimator type 1. See: Kraskov et al. (2004).
)doc");
  m.def("conditional_mutual_info", &conditional_mutual_info_wrapper,
        py::arg("X"), py::arg("Y"), py::arg("Z"), py::arg("k")=5,
        R"doc(Compute conditional mutual information using the KSG estimator.

Parameters
----------
X : ndarray of shape (N, dim_x)
    First dataset. Must be float64.
Y : ndarray of shape (N, dim_y)
    Second dataset. Must be float64.
Z : ndarray of shape (N, dim_z)
    Conditioning dataset. Must be float64.
k : int, optional
    Number of nearest neighbors. Default 5.

Returns
-------
value : float
    Conditional mutual information I(X; Y | Z) in nats. NaN if N <= k.
    Points whose k-th neighbor distance is 0 (k or more duplicates) are
    left out of the average; NaN if no point is left. Ties (quantized or
    clipped data) bias the estimate even when no point is left out; add
    low-amplitude noise to such data (Kraskov et al. 2004).

Notes
-----
Uses KSG estimator type 1. See: Kraskov et al. (2004).
)doc");
  m.def("mutual_info_lnc", &mutual_info_lnc_wrapper,
        py::arg("X"), py::arg("alpha"), py::arg("k")=5, py::arg("return_parts")=false,
        R"doc(Compute mutual information with the Local Nonuniformity Correction (LNC).

Estimator of Gao, Ver Steeg & Galstyan (2015) for strongly dependent variables:
the KSG type-2 estimate is corrected where the k nearest neighbors occupy a
much smaller, rotated rectangle than their max-norm rectangle.

Parameters
----------
X : ndarray of shape (N, d), d >= 2
    One column per scalar variable. Must be float64. The estimate is the
    multi-information I(x_1 : ... : x_d) = sum_j H(x_j) - H(x); for d = 2 it is
    the mutual information I(x_1; x_2).
alpha : float in [0, 1]
    Threshold of the correction: point i is corrected only if
    V_bar(i) / V(i) < alpha. Values from the paper: alpha = 0.37 for k = 5,
    d = 2 and alpha = 0.12 for k = 8, d = 5. alpha = 0 switches the correction
    off and returns the KSG type-2 estimate (Eq. 15 of the paper).
k : int, optional
    Number of nearest neighbors, k >= d. Default 5.
return_parts : bool, optional
    If True, return (I_LNC, I_KSG, fraction of points corrected). Default False.

Returns
-------
value : float or tuple
    I_LNC in nats. NaN if N <= k. Points whose k-th neighbor distance is 0
    (k or more duplicates) are left out of the averages; NaN if no point is left.

Notes
-----
For every sample x_i, with its k nearest neighbors in the Chebyshev metric:

    I_KSG = (d-1) psi(N) + psi(k) - (d-1)/k - < sum_j psi(n_j(i)) >
    V(i)     = prod_j h_j(i),  h_j(i) = max over neighbors of |x_mj - x_ij|
    V_bar(i) = prod_l max over neighbors of |(x_m - x_i) . v_l|
    I_LNC = I_KSG - < log(V_bar(i)/V(i)) if V_bar(i)/V(i) < alpha else 0 >

n_j(i) counts samples m != i with |x_mj - x_ij| <= h_j(i), and v_l are the
principal axes of the neighbor offsets x_m - x_i (PCA with the mean fixed at
x_i). For independent variables the few points that fall below alpha give a
small positive bias (about +0.01 nats for d = 2, k = 5, alpha = 0.37 and
+0.03 nats for d = 5, k = 8, alpha = 0.12 at N = 3000); a larger alpha
increases it. Unlike KSG, the correction is not invariant under a separate rescaling of
each column, because the PCA rectangle is not; the paper applies it to raw data.

See: Gao, Ver Steeg & Galstyan, "Efficient Estimation of Mutual Information for
Strongly Dependent Variables", AISTATS 2015.
)doc");
  m.def("transfer_entropy", &transfer_entropy_wrapper,
        py::arg("X"), py::arg("Y"), py::arg("tau")=1, py::arg("m")=1, py::arg("lag")=1,
        py::arg("dt")=1.e0, py::arg("k")=5, py::arg("trial")=0, py::arg("seed")=-1,
        py::arg("Thei")=0,
        R"doc(Compute transfer entropy from X to Y using the KSG estimator.

Parameters
----------
X : ndarray of shape (N, dim)
    Source time series. Must be float64.
Y : ndarray of shape (N, dim)
    Target time series. Must be float64.
tau : int, optional
    Time delay (in samples, >= 1). Default 1.
m : int, optional
    Embedding dimension for Y. Default 1.
lag : int, optional
    Time lag for embedding. Default 1.
dt : float, optional
    Physical time step between samples; rates are divided by tau * dt. Default 1.0.
k : int, optional
    Number of nearest neighbors. Default 5.
trial : int, optional
    Number of surrogate trials for significance testing. Default 0.
seed : int, optional
    Seed of the surrogate shuffles. Negative (default) draws a random seed.
Thei : int, optional
    Half-width of the Theiler window, in samples (>= 0). Sample pairs (t, t') with
    |t - t'| <= Thei are never neighbors of each other in the k-NN search or in the
    neighbor counts, which removes the bias from temporal correlation of densely
    sampled series. Default 0 (no exclusion beyond the point itself).
    The window acts on the time index t of the samples (X_t, Y_{t+tau}, Y_t^(m)).

Returns
-------
value : float
    Transfer entropy TE(X -> Y) per unit time, in nats / (tau * dt). NaN if the number of
    usable samples, Neff = N - tau - (m - 1) * lag, is below k + 2 * Thei + 1.

Notes
-----
Computed as conditional mutual information: TE = I(X_t; Y_{t+tau} | Y_t^(m)),
with Y_t^(m) = (Y_t, Y_{t-lag}, ..., Y_{t-(m-1)lag}). The source is not embedded.
See: Schreiber (2000), Kraskov et al. (2004).
)doc");
  m.def("information_flow", &information_flow_wrapper,
        py::arg("X"), py::arg("Y"), py::arg("tau")=1, py::arg("dt")=1.e0, py::arg("k")=5,
        py::arg("Z")=py::none(), py::arg("Thei")=0,
        R"doc(Compute information flow from X to Y using the KSG estimator.

Parameters
----------
X : ndarray of shape (N, dim)
    Source time series. Must be float64.
Y : ndarray of shape (N, dim)
    Target time series. Must be float64.
tau : int, optional
    Time delay (in samples, >= 1). Default 1.
dt : float, optional
    Physical time step between samples; rates are divided by tau * dt. Default 1.0.
k : int, optional
    Number of nearest neighbors. Default 5.
Z : ndarray of shape (N, dim_z), optional
    Conditioning time series. If given, the conditional information flow
    from X to Y given Z is returned. Default None.
Thei : int, optional
    Half-width of the Theiler window, in samples (>= 0). Sample pairs (t, t') with
    |t - t'| <= Thei are never neighbors of each other in the k-NN search or in the
    neighbor counts, which removes the bias from temporal correlation of densely
    sampled series. Default 0 (no exclusion beyond the point itself).
    The window acts on the time index t of the samples (X_t, Y_t, Y_{t+tau}, Z_t),
    and is applied to both (conditional) mutual informations.

Returns
-------
value : float
    Information flow T_{X->Y}: rate of change of I(X; Y) caused by the evolution of Y
    with X held fixed (information flowing from X to Y), in nats per unit time.
    NaN if N - tau < k + 2 * Thei + 1.

Notes
-----
Based on the decomposition

    dI/dt = dI_X + dI_Y + Leak

The estimate is

    T_{X->Y}   = [I(X_t; Y_{t+tau}) - I(X_t; Y_t)] / (tau dt)
    T_{X->Y|Z} = [I(X_t; Y_{t+tau} | Z_t) - I(X_t; Y_t | Z_t)] / (tau dt)

with t = 0, ..., N - tau - 1. The conditional mutual informations use the
KSG estimator of Frenzel & Pompe (2007). With Z = Y, T_{X->Y|Z} equals the
transfer entropy I(X_t; Y_{t+tau} | Y_t) / (tau dt).

See: Horowitz & Esposito (2014).
)doc");
  m.def("transfer_entropy_causal_map", &transfer_entropy_causal_map_wrapper,
        py::arg("X"), py::arg("tau"), py::arg("m")=1, py::arg("lag")=1,
        py::arg("dt")=1.e0, py::arg("k")=5, py::arg("trial")=0, py::arg("n_threads")=1,
        py::arg("seed")=1234, py::arg("Thei")=0,
        R"doc(Compute a transfer entropy causal map for multivariate time series.

Parameters
----------
X : ndarray of shape (N, Nt) or (N, Nt, dim)
    Multivariate time series with N variables and Nt time steps.
    Must be float64.
tau : ndarray of shape (N,), dtype int32
    Time delay (in samples, >= 1) for each variable.
m : int, optional
    Embedding dimension. Default 1.
lag : int, optional
    Time lag for embedding. Default 1.
dt : float, optional
    Physical time step between samples; rates are divided by tau * dt. Default 1.0.
k : int, optional
    Number of nearest neighbors. Default 5.
trial : int, optional
    Number of surrogate trials. Default 0.
n_threads : int, optional
    Number of OpenMP threads. Default 1.
seed : int, optional
    Seed of the surrogate shuffles; each pair uses (seed, j, i), so the result
    does not depend on n_threads. Default 1234.
Thei : int, optional
    Half-width of the Theiler window, in samples (>= 0). Sample pairs (t, t') with
    |t - t'| <= Thei are never neighbors of each other in the k-NN search or in the
    neighbor counts, which removes the bias from temporal correlation of densely
    sampled series. Default 0 (no exclusion beyond the point itself).

Returns
-------
value : ndarray of shape (N, N)
    Causal map where entry [i, j] is TE(X_j -> X_i).
    Diagonal entries, and entries with fewer than k + 2 * Thei + 1 usable samples, are NaN.
)doc");
  m.def("information_flow_causal_map", &information_flow_causal_map_dispatcher,
        py::arg("X"),
        py::arg("tau")       = py::int_(1),
        py::arg("mask")      = py::none(),
        py::arg("dt")        = 1.0,
        py::arg("k")         = 5,
        py::arg("n_threads") = 1,
        py::arg("full")      = false,
        py::arg("Z")         = py::none(),
        py::arg("Thei")      = 0,
        R"doc(Compute an information flow causal map for multivariate time series.

Two modes depending on whether *mask* is supplied:

**No mask (default)** — full or IF-only computation:
  tau : scalar int, or ndarray of shape (N,), dtype int32, with the same
      value for every variable (a scalar is broadcast; unequal values raise
      ValueError).
  X may be 2D (N, Nt) or 3D (N, Nt, dim).

**With mask** — compute only the requested pairs:
  tau  : as above.
  mask : ndarray of shape (N, N), dtype bool.
      A pair (i, j), i != j, is computed if mask[i, j] or mask[j, i] is True;
      both directions of that pair are then filled in (IF_map[i, j] and
      IF_map[j, i], and Leak and dI). Pairs with neither entry set are 0.
  X must be 2D (N, Nt).

Parameters common to both modes
---------------------------------
X : ndarray, float64
    Multivariate time series, one row per variable.
dt : float, optional
    Physical time step between samples; rates are divided by tau * dt. Default 1.0.
k : int, optional
    Number of nearest neighbors. Default 5.
n_threads : int, optional
    Number of OpenMP threads. Default 1.
full : bool, optional
    If False (default), return only IF_map (skips the dI MI call and Leak computation).
    If True, return a tuple (IF_map, Leak_map, dI_map).
Z : ndarray of shape (Nt,) or (Nt, dim_z), optional
    Conditioning time series shared by all pairs. If given, every mutual
    information is replaced by the conditional mutual information given Z_t
    (conditional causal map). X may then be 2D or 3D in both modes.
    Default None.
Thei : int, optional
    Half-width of the Theiler window, in samples (>= 0). Sample pairs (t, t') with
    |t - t'| <= Thei are never neighbors of each other in the k-NN search or in the
    neighbor counts, which removes the bias from temporal correlation of densely
    sampled series. Default 0 (no exclusion beyond the point itself).
    Applied to every (conditional) mutual information of the map.

Returns
-------
When full=False : ndarray of shape (N, N)
    IF_map only.  IF_map[i, j] = IF from X_j to X_i.
    Diagonal entries are NaN.  Unmasked entries are 0 (masked mode).
When full=True : tuple of three ndarray of shape (N, N)
    (IF_map, Leak_map, dI_map).  IF_map[i, j] = IF from X_j to X_i.
    Diagonal entries are NaN.  Unmasked entries are 0 (masked mode).
Computed entries are NaN if Nt - tau < k + 2 * Thei + 1 (no k-th neighbor).

Notes
-----
With Z, for each pair (i, j) and t = 0, ..., Nt - tau - 1,

    IF_map[i, j] = [I(X_j,t; X_i,t+tau | Z_t) - I(X_j,t; X_i,t | Z_t)] / (tau dt)
    dI_map[i, j] = [I(X_i,t+tau; X_j,t+tau | Z_t) - I(X_i,t; X_j,t | Z_t)] / (tau dt)
    Leak_map     = dI_map - IF_map - IF_map.T

Z is held at time t in every term, so dI_map is the change of I(X_i; X_j | Z_t)
caused by the evolution of X_i and X_j only, and Leak_map keeps its meaning of
the part of that change not split into the two flows. IF_map[i, j] equals the
single-pair conditional information flow from X_j to X_i (information_flow with Z).
)doc");
}
