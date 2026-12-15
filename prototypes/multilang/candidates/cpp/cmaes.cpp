// Compact CMA-ES with restarts (Eigen); see candidates/python/cmaes.py.
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "blade.hpp"

class CMAES {
public:
    CMAES(int budget, int dim) : budget_(budget), n_(dim), rng_(std::random_device{}()) {}

    void operator()(blade::BlackBox &f) {
        const Eigen::VectorXd lb = Eigen::Map<const Eigen::VectorXd>(f.lower().data(), n_);
        const Eigen::VectorXd ub = Eigen::Map<const Eigen::VectorXd>(f.upper().data(), n_);
        while (true) run(f, lb, ub);
    }

private:
    void run(blade::BlackBox &f, const Eigen::VectorXd &lb, const Eigen::VectorXd &ub) {
        const int n = n_;
        const int lam = 4 + static_cast<int>(3 * std::log(n));
        const int mu = lam / 2;
        Eigen::VectorXd w(mu);
        for (int i = 0; i < mu; ++i) w[i] = std::log(mu + 0.5) - std::log(i + 1.0);
        w /= w.sum();
        const double mueff = 1.0 / w.squaredNorm();
        const double cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n);
        const double cs = (mueff + 2) / (n + mueff + 5);
        const double c1 = 2 / ((n + 1.3) * (n + 1.3) + mueff);
        const double cmu =
            std::min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2.0) * (n + 2.0) + mueff));
        const double damps = 1 + 2 * std::max(0.0, std::sqrt((mueff - 1) / (n + 1)) - 1) + cs;
        const double chin = std::sqrt(n) * (1 - 1.0 / (4 * n) + 1.0 / (21.0 * n * n));

        std::uniform_real_distribution<double> unif(0.0, 1.0);
        std::normal_distribution<double> gauss(0.0, 1.0);
        Eigen::VectorXd mean(n);
        for (int i = 0; i < n; ++i) mean[i] = lb[i] + unif(rng_) * (ub[i] - lb[i]);
        double sigma = 0.3 * (ub - lb).maxCoeff();
        Eigen::VectorXd pc = Eigen::VectorXd::Zero(n), ps = Eigen::VectorXd::Zero(n);
        Eigen::MatrixXd B = Eigen::MatrixXd::Identity(n, n), C = B, invsqrt = B;
        Eigen::VectorXd D = Eigen::VectorXd::Ones(n);
        long long evals = 0, eigen_at = 0;
        Eigen::MatrixXd x(lam, n);
        std::vector<double> fit(lam);
        std::vector<int> idx(lam);
        std::vector<double> xi(n);
        while (true) {
            for (int k = 0; k < lam; ++k) {
                Eigen::VectorXd z(n);
                for (int i = 0; i < n; ++i) z[i] = gauss(rng_);
                Eigen::VectorXd cand = mean + sigma * (B * D.cwiseProduct(z));
                cand = cand.cwiseMax(lb).cwiseMin(ub);
                x.row(k) = cand.transpose();
                for (int i = 0; i < n; ++i) xi[i] = cand[i];
                fit[k] = f(xi);
            }
            evals += lam;
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return fit[a] < fit[b]; });
            Eigen::MatrixXd sel(mu, n);
            for (int i = 0; i < mu; ++i) sel.row(i) = x.row(idx[i]);
            const Eigen::VectorXd old = mean;
            mean = sel.transpose() * w;
            const Eigen::VectorXd yw = (mean - old) / sigma;
            ps = (1 - cs) * ps + std::sqrt(cs * (2 - cs) * mueff) * (invsqrt * yw);
            const bool hsig = ps.norm() / std::sqrt(1 - std::pow(1 - cs, 2.0 * evals / lam)) /
                                  chin <
                              1.4 + 2.0 / (n + 1);
            pc = (1 - cc) * pc + (hsig ? 1.0 : 0.0) * std::sqrt(cc * (2 - cc) * mueff) * yw;
            const Eigen::MatrixXd art = (sel.rowwise() - old.transpose()) / sigma;
            C = (1 - c1 - cmu) * C +
                c1 * (pc * pc.transpose() + (hsig ? 0.0 : 1.0) * cc * (2 - cc) * C) +
                cmu * art.transpose() * w.asDiagonal() * art;
            sigma *= std::exp((cs / damps) * (ps.norm() / chin - 1));
            if (evals - eigen_at > lam / (c1 + cmu) / n / 10) {
                eigen_at = evals;
                C = (C + C.transpose()) / 2;
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(C);
                B = es.eigenvectors();
                D = es.eigenvalues().cwiseMax(1e-20).cwiseSqrt();
                invsqrt = B * D.cwiseInverse().asDiagonal() * B.transpose();
            }
            if (sigma * D.maxCoeff() < 1e-12 || sigma * D.maxCoeff() > 1e6) return;
        }
    }

    int budget_, n_;
    std::mt19937_64 rng_;
};

BLADE_REGISTER(CMAES)
