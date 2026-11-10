# Paper notes
(Draft written with Claude on Nov 10. Read each paper's abstract and results, verify, and rewrite in my own words.)

## 1. Moody & Saffell (2001), Learning to Trade via Direct Reinforcement
- Citation: Moody, J., & Saffell, M. (2001). Learning to trade via direct reinforcement. IEEE Transactions on Neural Networks, 12(4), 875-889.
- Problem: How to make trading and asset-allocation decisions automatically, without first building a price-forecasting model.
- Method: Recurrent Reinforcement Learning (RRL), a "direct" RL method. The agent learns the trading decision itself instead of a value function (as Q-learning does). It is trained to maximize risk-adjusted return (the differential Sharpe ratio) and includes transaction costs.
- Data: Real financial data: an intraday currency (forex) trader, and a monthly allocation between the S&P 500 and Treasury bills.
- Main result: RRL produced better trading strategies than Q-learning, with a simpler setup.
- What I use / how my project is different: I also count transaction costs and judge by Sharpe ratio, and I also trade the S&P 500 (SPY). Unlike RRL, I use a modern deep RL algorithm (PPO) from a library, and daily data.

## 2. Schulman et al. (2017), Proximal Policy Optimization Algorithms
- Citation: Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Problem: Earlier policy-gradient methods were unstable (big updates could ruin the policy) or complicated (TRPO).
- Method: PPO "clips" each update so the new policy cannot move too far from the old one. This allows several training passes over the same data while staying stable.
- Data: Standard RL benchmarks: robot control simulations (MuJoCo) and Atari games. Not finance.
- Main result: PPO was as good as or better than other policy-gradient methods while being much simpler to implement.
- What I use / how my project is different: PPO is my main algorithm (Stable-Baselines3). I apply it to trading, which the paper did not test.

## 3. Jiang, Xu & Liang (2017), A Deep RL Framework for the Financial Portfolio Management Problem
- Citation: Jiang, Z., Xu, D., & Liang, J. (2017). A deep reinforcement learning framework for the financial portfolio management problem. arXiv:1706.10059.
- Problem: How to split money across many assets and keep re-balancing it, using deep RL.
- Method: A deterministic policy-gradient framework with a shared small network applied to each asset ("EIIE"), a memory of past portfolio weights, and online training as new data arrives. Includes transaction costs.
- Data: Cryptocurrency market data (several coins, 30-minute steps). (verify)
- Main result: Beat standard portfolio-selection benchmarks in back-tests, even with commission costs.
- What I use / how my project is different: Shows deep RL can be applied to trading with costs. My project is simpler: one asset, only "in or out", daily stock data.

## 4. Deng et al. (2017), Deep Direct Reinforcement Learning for Financial Signal Representation and Trading
- Citation: Deng, Y., Bao, F., Kong, Y., Ren, Z., & Dai, Q. (2017). Deep direct reinforcement learning for financial signal representation and trading. IEEE Transactions on Neural Networks and Learning Systems, 28(3), 653-664. (verify; published online in 2016)
- Problem: Market data is noisy; hand-made features may miss useful patterns.
- Method: Combines deep learning (to learn features from raw prices) with direct RL like Moody & Saffell (to make trading decisions). Adds fuzzy learning to handle noise.
- Data: Futures markets, such as stock index futures and commodity futures. (verify)
- Main result: Did better than the plain direct-RL approach and other baselines in back-tests.
- What I use / how my project is different: I use simple hand-made features (returns, moving averages, RSI, volatility) instead of learned ones, and a library RL algorithm.

## 5. Liu et al. (2020), FinRL
- Citation: Liu, X.-Y., Yang, H., Chen, Q., Zhang, R., Yang, L., Xiao, B., & Wang, C. D. (2020). FinRL: A deep reinforcement learning library for automated stock trading in quantitative finance. arXiv:2011.09607. (verify author list)
- Problem: Building RL trading systems from scratch is hard and slow for beginners.
- Method: An open-source library with ready-made trading environments (in the Gym style), standard RL algorithms, and back-testing with transaction costs.
- Data: US stock data (for example, Dow 30 stocks) for tutorials on single-stock trading, multi-stock trading and portfolio allocation.
- Main result: A framework and tutorials; its demo agents beat simple baselines in back-tests.
- What I use / how my project is different: Same approach as mine (a Gym environment plus Stable-Baselines3), but I built my own small environment so I control every detail (costs, timing, no data leakage).

## 6. Mnih et al. (2015), Human-level control through deep reinforcement learning
- Citation: Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. Nature, 518(7540), 529-533.
- Problem: Can one RL  agent learn many different tasks directly from raw inputs (screen pixels)?
- Method: Deep Q-Network (DQN): a neural network that estimates Q-values, trained with "experience replay" and a separate "target network" for stability.
- Data: 49 Atari 2600 games.
- Main result: Reached human-level play on many games with the same network and settings.
- What I use / how my project is different: DQN started modern deep RL. It is a value-based method; I use policy-based methods (PPO, A2C). My action space is also small and discrete (0 or 1), similar to DQN's setting.