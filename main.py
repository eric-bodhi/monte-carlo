import numpy as np
import matplotlib.pyplot as plt


class MonteCarlo:
    def __init__(self, stock_price=100, annual_volatility=0.20, annual_return=0.05, num_paths=100, num_days=252):
        self.stock_price = stock_price
        self.annual_volatility = annual_volatility
        self.annual_return = annual_return
        self.num_paths = num_paths
        self.num_days = num_days

        self.trading_days = 1 / 252
        self.price_paths = np.zeros((num_paths, num_days))
        self.rng = np.random.default_rng()

    # helper factory function just to think of years instead of days
    @classmethod
    def from_years(cls, years=1, **kwargs):
        return cls(num_days=int(years * 252), **kwargs)

    # https://en.wikipedia.org/wiki/Geometric_Brownian_motion
    def simulate_gbm(self):
        Z = self.rng.standard_normal((self.num_paths, self.num_days - 1))
        drift = (self.annual_return - 0.5 * (self.annual_volatility ** 2)) * self.trading_days
        shock = self.annual_volatility * np.sqrt(self.trading_days) * Z
        return np.exp(drift + shock)

    def simulate(self):
        daily_factors = self.simulate_gbm()
        self.price_paths[:, 0] = self.stock_price
        self.price_paths[:, 1:] = self.stock_price * np.cumprod(daily_factors, axis=1)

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


if __name__ == "__main__":
    mc = MonteCarlo.from_years(years=1, num_paths=100)
    mc.simulate()
    mc.plot()
