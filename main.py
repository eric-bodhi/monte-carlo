
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
 
 
class MonteCarlo:
    """
    Simulates stock price paths under geometric Brownian motion.
 
    `annual_return` is the *drift* used in the simulation, not necessarily
    the real-world expected return. For illustrative / real-world paths
    (e.g. the demo plot below) it can be the stock's expected return. For
    OPTION PRICING it must equal the risk-free rate, since risk-neutral
    valuation requires simulating under the risk-neutral measure.
    `AsianOptionPricer` (below) enforces this automatically so you can't
    accidentally price with the wrong drift.
    """
 
    def __init__(self, stock_price=100, annual_volatility=0.20, annual_return=0.05,
                 num_paths=100, num_days=252):
        self.stock_price = stock_price
        self.annual_volatility = annual_volatility
        self.annual_return = annual_return
        self.num_paths = num_paths
        self.num_days = num_days
 
        self.dt = 1 / 252
        self.price_paths = np.zeros((num_paths, num_days))
        self.rng = np.random.default_rng()
 
    # helper factory function just to think of years instead of days
    @classmethod
    def from_years(cls, years=1, **kwargs):
        # +1 so that `years` worth of *increments* happen after day 0 --
        # i.e. the last simulated point lands exactly at t = years, not
        # (years*252 - 1)/252. See note in the write-up.
        return cls(num_days=int(years * 252) + 1, **kwargs)
 
    # https://en.wikipedia.org/wiki/Geometric_Brownian_motion
    def simulate_gbm(self):
        Z = self.rng.standard_normal((self.num_paths, self.num_days - 1))
        drift = (self.annual_return - 0.5 * (self.annual_volatility ** 2)) * self.dt
        shock = self.annual_volatility * np.sqrt(self.dt) * Z
        return np.exp(drift + shock)
 
    def simulate(self):
        daily_factors = self.simulate_gbm()
        self.price_paths[:, 0] = self.stock_price
        self.price_paths[:, 1:] = self.stock_price * np.cumprod(daily_factors, axis=1)
        return self.price_paths
 
    def plot(self):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [3, 1]}
        )
 
        ax1.plot(self.price_paths.T, alpha=0.3, linewidth=1)
 
        mean_path = np.mean(self.price_paths, axis=0)
        median_path = np.median(self.price_paths, axis=0)
        ax1.plot(mean_path, color='red', linewidth=2.5, label='Mean trajectory')
        ax1.plot(median_path, color='green', linewidth=2.5, label='Median trajectory')
 
        years = self.num_days / 252
        ax1.set_title(f'Monte Carlo simulation ({self.num_paths} paths, {self.num_days} days / {years:.1f} yrs)')
        ax1.set_xlabel('Trading days')
        ax1.set_ylabel('Stock price ($)')
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax1.legend(loc='upper left')
 
        final_prices = self.price_paths[:, -1]
        mean_final = np.mean(final_prices)
        median_final = np.median(final_prices)
 
        ax2.hist(final_prices, bins=30, orientation='horizontal', color='skyblue', edgecolor='black', alpha=0.7)
        ax2.axhline(mean_final, color='red', linestyle='--', linewidth=2, label=f'Mean:   ${mean_final:.2f}')
        ax2.axhline(median_final, color='green', linestyle='--', linewidth=2, label=f'Median: ${median_final:.2f}')
        ax2.axhline(self.stock_price, color='black', linestyle=':', linewidth=1.5, label=f'Start:  ${self.stock_price:.2f}')
        ax2.set_title('Ending price distribution')
        ax2.set_xlabel('Frequency')
        ax2.grid(True, linestyle='--', alpha=0.5)
        ax2.legend(loc='upper right')
 
        plt.tight_layout()
        plt.show()
 
 
class AsianOptionPricer(MonteCarlo):
    """
    Prices a discretely-monitored, fixed-strike arithmetic-average Asian
    option by Monte Carlo, optionally using the geometric-average Asian
    option (which has a closed-form price) as a control variate.
 
    Reference: Kemna, A.G.Z. and Vorst, A.C.F. (1990), "A pricing method
    for options based on average asset values", Journal of Banking &
    Finance, 14(1), pp. 113-129.
 
    Monitoring dates are t_i = i*dt for i = 1, ..., n (n = num_days - 1),
    i.e. the initial spot at t=0 is NOT included in the average -- this
    matches the standard Asian-option contract definition and is the
    convention the closed-form formula below assumes.
    """
 
    def __init__(self, strike, risk_free_rate=0.05, option_type='call', **kwargs):
        if option_type not in ('call', 'put'):
            raise ValueError("option_type must be 'call' or 'put'")
        kwargs.pop('annual_return', None)  # pricing MUST use the risk-neutral drift
        super().__init__(annual_return=risk_free_rate, **kwargs)
        self.strike = strike
        self.risk_free_rate = risk_free_rate
        self.option_type = option_type
 
        self.n_monitors = self.num_days - 1          # points averaged over
        self.T = self.n_monitors * self.dt            # maturity in years
 
    def _payoff(self, average):
        if self.option_type == 'call':
            return np.maximum(average - self.strike, 0.0)
        return np.maximum(self.strike - average, 0.0)
 
    def geometric_asian_closed_form(self):
        """Kemna-Vorst closed-form price of the discretely-monitored
        geometric-average Asian option (used as the control variate)."""
        n, T = self.n_monitors, self.T
        r, sigma = self.risk_free_rate, self.annual_volatility
        S0, K = self.stock_price, self.strike
 
        sigma_G2 = sigma ** 2 * (n + 1) * (2 * n + 1) / (6 * n ** 2)
        sigma_G = np.sqrt(sigma_G2)
        mu_G = (r - 0.5 * sigma ** 2) * (n + 1) / (2 * n) + 0.5 * sigma_G2
 
        d1 = (np.log(S0 / K) + (mu_G + 0.5 * sigma_G2) * T) / (sigma_G * np.sqrt(T))
        d2 = d1 - sigma_G * np.sqrt(T)
        forward = S0 * np.exp(mu_G * T)
 
        if self.option_type == 'call':
            return np.exp(-r * T) * (forward * norm.cdf(d1) - K * norm.cdf(d2))
        return np.exp(-r * T) * (K * norm.cdf(-d2) - forward * norm.cdf(-d1))
 
    def price(self, use_control_variate=True):
        self.simulate()
        discount = np.exp(-self.risk_free_rate * self.T)
        monitored = self.price_paths[:, 1:]            # exclude t=0
 
        arithmetic_avg = monitored.mean(axis=1)
        geometric_avg = np.exp(np.log(monitored).mean(axis=1))
 
        Y = discount * self._payoff(arithmetic_avg)     # discounted arithmetic payoff
        naive_price = Y.mean()
        naive_se = Y.std(ddof=1) / np.sqrt(self.num_paths)
 
        result = {'naive_price': naive_price, 'naive_se': naive_se}
 
        if use_control_variate:
            X = discount * self._payoff(geometric_avg)  # discounted geometric payoff
            geo_price = self.geometric_asian_closed_form()  # E[X], known exactly
 
            beta = np.cov(Y, X, ddof=1)[0, 1] / np.var(X, ddof=1)
            Y_cv = Y - beta * (X - geo_price)
 
            cv_price = Y_cv.mean()
            cv_se = Y_cv.std(ddof=1) / np.sqrt(self.num_paths)
 
            result.update({
                'geo_closed_form': geo_price,
                'beta': beta,
                'cv_price': cv_price,
                'cv_se': cv_se,
                'variance_reduction_factor': (naive_se / cv_se) ** 2,
            })
 
        return result
 
 
def convergence_study(path_counts, **pricer_kwargs):
    """Runs naive vs. control-variate pricing across a range of num_paths
    to show how the standard error shrinks (and by how much CV helps)."""
    naive_ses, cv_ses, prices = [], [], []
    for n in path_counts:
        pricer = AsianOptionPricer(num_paths=n, **pricer_kwargs)
        res = pricer.price()
        naive_ses.append(res['naive_se'])
        cv_ses.append(res['cv_se'])
        prices.append(res['cv_price'])
 
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(path_counts, naive_ses, 'o-', label='Naive MC')
    ax.loglog(path_counts, cv_ses, 's-', label='Control variate (Kemna-Vorst)')
    ax.loglog(path_counts, naive_ses[0] / np.sqrt(np.array(path_counts) / path_counts[0]),
              'k--', alpha=0.4, label=r'$O(1/\sqrt{N})$ reference')
    ax.set_xlabel('Number of paths (N)')
    ax.set_ylabel('Standard error')
    ax.set_title('Variance reduction via geometric-Asian control variate')
    ax.legend()
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.show()
 
    return {'path_counts': path_counts, 'naive_se': naive_ses, 'cv_se': cv_ses, 'cv_price': prices}
 
 
if __name__ == "__main__":
    # 1. Illustrative real-world paths (unchanged demo)
    mc = MonteCarlo.from_years(years=1, num_paths=100)
    mc.simulate()
    mc.plot()
 
    # 2. Price an arithmetic Asian call, naive vs. control-variate
    pricer = AsianOptionPricer(strike=100, risk_free_rate=0.05, annual_volatility=0.20,
                                stock_price=100, option_type='call',
                                num_paths=50_000, num_days=253)  # ~1yr, daily monitoring
    res = pricer.price()
 
    print(f"Geometric closed-form (control, exact): {res['geo_closed_form']:.4f}")
    print(f"Naive MC price:   {res['naive_price']:.4f}  (SE {res['naive_se']:.4f}, "
          f"95% CI ±{1.96*res['naive_se']:.4f})")
    print(f"CV MC price:      {res['cv_price']:.4f}  (SE {res['cv_se']:.4f}, "
          f"95% CI ±{1.96*res['cv_se']:.4f})")
    print(f"Optimal beta:     {res['beta']:.4f}")
    print(f"Variance reduction factor: {res['variance_reduction_factor']:.1f}x")
 
    # 3. Convergence study / variance-reduction plot
    convergence_study([100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
                       strike=100, risk_free_rate=0.05, annual_volatility=0.20,
                       stock_price=100, option_type='call', num_days=253)
    
