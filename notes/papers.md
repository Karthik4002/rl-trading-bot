 representation and trading. IEEE Transactions on Neural Networks and Learning Systems, 28(3), 653-664. (verify; published online in 2016)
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
- Problem: Can one RL agent learn many different tasks directly from raw inputs (screen pixels)?
- Method: Deep Q-Network (DQN): a neural network that estimates Q-values, trained with "experience replay" and a separate "target network" for stability.
- Data: 49 Atari 2600 games.
- Main result: Reached human-level play on many games with the same network and settings.
- What I use / how my project is different: DQN started modern deep RL. It is a value-based method; I use policy-based methods (PPO, A2C). My action space is also small and discrete (0 or 1), similar to DQN's setting.