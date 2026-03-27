Here are comprehensive notes for **Stanford CS224R: Deep Reinforcement Learning (Spring 2025) - Lecture 1**, covering the core concepts, mathematical foundations, and implementation considerations.

### 1. Introduction to Deep Reinforcement Learning

Reinforcement Learning (RL) focuses on **decision-making problems** where a system must make a sequence of decisions based on a stream of information. The goal is to optimize behavior through interaction [[00:57](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=57)].

- **Deep RL:** Specifically emphasizes solutions that scale to **deep neural networks**, moving beyond tabular or linear methods to handle high-dimensional inputs like images or text.
    
- **Discovery:** A key aspect of RL is its ability to discover new strategies (e.g., AlphaGo’s "Move 37") rather than simply mimicking human data [[09:41](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=581)].
    

### 2. Reinforcement Learning vs. Supervised Learning

The lecture highlights two fundamental differences between RL and standard Supervised Learning (SL) [[02:30](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=150)]:

|**Feature**|**Supervised Learning**|**Reinforcement Learning**|
|---|---|---|
|**Data Source**|Labeled dataset $(X, Y)$, often IID.|Experience (trajectories) collected by the agent.|
|**Feedback**|Explicit "ground truth" labels.|Indirect feedback via a scalar **Reward**.|
|**Distribution**|Fixed distribution $P(x, y)$.|Policy-dependent: The agent's actions change the data it sees.|

### 3. Mathematical Foundations: The MDP Framework

Behavior is modeled as a **Markov Decision Process (MDP)** or a **Partially Observed MDP (POMDP)**.

#### Core Components

- **State ($s$):** A complete description of the world.
    
- **Observation ($o$):** A partial or noisy view of the state (e.g., a camera image in a robot) [[17:49](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=1069)].
    
- **Action ($a$):** The decision made by the agent at each time step $t$.
    
- **Trajectory ($\tau$):** A sequence of states and actions: $\tau = (s_1, a_1, s_2, a_2, ..., s_T, a_T)$ [[19:03](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=1143)].
    
- **Reward ($r(s, a)$):** A scalar value indicating the "goodness" of an action in a state [[19:29](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=1169)].
    

#### The Markov Property

The future is independent of the past, given the present [21:48].

$$P(s_{t+1} | s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} | s_t, a_t)$$

Which is basically the probability of going to state s_t+1 from state s_t and a_t
If you only have observations, you must often use history (memory) to approximate the state [35:34].

### 4. The Reinforcement Learning Objective

The goal is to find a policy $\pi_\theta(a|s)$ that maximizes the **expected sum of rewards** [[44:00](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=2640)].

#### The Trajectory Distribution

The probability of a trajectory $\tau$ under policy $\pi$ with $Pi(s_1)$ as initial state probability is:

$$P(\tau | \pi) = P(s_1) \prod_{t=1}^T \pi(a_t | s_t) P(s_{t+1} | s_t, a_t)$$

Note: This includes the initial state distribution, the policy, and the environment dynamics.

#### Optimization Goal

Maximize the objective function $J(\pi)$ which is an expectation of the sum of rewards:

$$J(\pi) = argmax_\pi (\mathbb{E}_{\tau \sim P(\tau | \pi)} \left[ \sum_{t=1}^T r(s_t, a_t) \right])$$

#### Discounting

To prioritize immediate rewards over distant ones, a discount factor $\gamma \in [0, 1]$ is often applied [46:17]:

$$G_t = \sum_{k=0}^\infty \gamma^k r_{t+k}$$

### 5. Evaluating Policies: Value Functions

To optimize behavior, we must estimate how "good" a state or action is [[48:48](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=2928)]:

1. Value Function ($V^\pi(s)$): The expected total reward starting from state $s$ and following policy $\pi$.
    
    $$V^\pi(s) = \mathbb{E}_\pi \left[ \sum_{t'=t}^T r(s_{t'}, a_{t'}) | s_t = s \right]$$
    
2. **Q-Function ($Q^\pi(s, a)$):** The expected total reward starting from state $s$, taking action $a$, and then following policy $\pi$ [[49:30](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=2970)].
    

<b><i>Note: remember that the world is stochastic (dynamic) and thus the policy function also becomes stochastic.  </b></i>

### 6. The Landscape of RL Algorithms

The course will cover several families of algorithms, each making different trade-offs [[50:03](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=3003)]:

- **Imitation Learning:** Mimicking expert demonstrations.
    
- **Policy Gradients:** Directly differentiating the objective $J(\pi)$ to update $\pi_\theta$.
    
- **Actor-Critic:** Using a value function (Critic) to update the policy (Actor).
    
- **Value-Based Methods:** Estimating the optimal value function $V^*$ or $Q^*$ (e.g., DQN/D3QN variants) and deriving the policy from it.
    
- **Model-Based RL:** Learning the dynamics $P(s_{t+1}|s_t, a_t)$ to plan future actions.

### Visual Guide & Key Slides

- **[[08:23](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=503)] Robotics Examples:** Chelsea Finn shows robots learning to fold laundry and dance, illustrating how RL transfers from simulation to the real world.
    
- **[[13:08](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=788)] The Learning Process:** A "young" Chelsea Finn is shown training a robot to insert blocks into a cube, demonstrating the "learning by practice" loop.
    
- **[[21:19](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=1279)] Markov Chain Diagram:** A visual representation of the transitions from $s_1 \xrightarrow{a_1} s_2 \xrightarrow{a_2} s_3$, showing how dynamics ($P(s_{t+1}|s_t, a_t)$) link states.
    
- **[[34:01](http://www.youtube.com/watch?v=EvHRQhMX7_w&t=2041)] Policy Representation:** A slide showing a Neural Network (CNN or Transformer) as the policy $\pi$, mapping inputs (states/images) to output actions.
    

[https://www.youtube.com/watch?v=EvHRQhMX7_w](https://www.youtube.com/watch?v=EvHRQhMX7_w)