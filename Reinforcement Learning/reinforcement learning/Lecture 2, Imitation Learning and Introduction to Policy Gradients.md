### CS224R Lecture 2: Imitation Learning and Introduction to Policy Gradients

This lecture transitions from the formal definitions of MDPs into the first practical ways to solve them: **Imitation Learning** (learning from demonstrations) and the beginning of **Policy Gradients**.

---

## 1. Behavioral Cloning (BC)

Behavioral Cloning is the simplest form of Imitation Learning. It treats RL as a Supervised Learning problem.

- **The Process:** You collect a dataset of "expert" trajectories $\mathcal{D} = \{(\mathbf{s}_1, \mathbf{a}_1), (\mathbf{s}_2, \mathbf{a}_2), \dots, (\mathbf{s}_N, \mathbf{a}_N)\}$.
    
- The Objective: Train a policy $\pi_\theta(\mathbf{a}|\mathbf{s})$ to minimize the difference between the predicted action and the expert action.
    
    $$\theta^* = \arg\min_\theta \sum_i \|\pi_\theta(\mathbf{s}_i) - \mathbf{a}_i\|^2$$
    

### The Distribution Shift Problem

The fatal flaw of Behavioral Cloning is **compounding error**.

1. In Supervised Learning, we assume data is IID (Independent and Identically Distributed).
    
2. In RL, the agent's actions determine future states.
    
3. If the agent makes a tiny mistake, it enters a state the expert never visited.
    
4. Because the agent has no training data for this "new" state, it makes a bigger mistake, leading to a total system failure.
    

---

## 2. DAgger: Dataset Aggregation

To fix the distribution shift, we use **DAgger** (Dataset Aggregation). The goal is to collect data where the agent is likely to make mistakes but get the "correct" labels from the expert.

**The DAgger Loop:**

1. Train $\pi_\theta(\mathbf{a}_t|\mathbf{s}_t)$ from human data $\mathcal{D}$.
    
2. Run $\pi_\theta(\mathbf{a}_t|\mathbf{s}_t)$ to get new trajectories $\mathcal{D}_\pi$.
    
3. Ask a human/expert to label $\mathcal{D}_\pi$ with the actions they _would_ have taken.
    
4. Aggregate: $\mathcal{D} \leftarrow \mathcal{D} \cup \mathcal{D}_\pi$.
    
5. Repeat.
    

**Limitation:** DAgger requires a "human-in-the-loop" who is constantly available to label new data, which is often expensive or impossible.

---

## 3. Introduction to Policy Gradients

If we don't have an expert, we must learn from the **Reward Signal** $r(\mathbf{s}, \mathbf{a})$. We do this by directly optimizing the policy parameters $\theta$.

### The Objective Function

We want to maximize the expected reward:

$$J(\theta) = \mathbb{E}_{\tau \sim p_\theta(\tau)} \left[ \sum_{t=1}^T r(\mathbf{s}_t, \mathbf{a}_t) \right]$$

### The Policy Gradient Theorem

To improve the policy, we move $\theta$ in the direction of the gradient $\nabla_\theta J(\theta)$. Using the "Log-Derivative Trick," we derive the basic Policy Gradient:

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^N \left( \sum_{t=1}^T \nabla_\theta \log \pi_\theta(\mathbf{a}_{it}|\mathbf{s}_{it}) \right) \left( \sum_{t=1}^T r(\mathbf{s}_{it}, \mathbf{a}_{it}) \right)$$

**Intuition:**

- If a trajectory resulted in a **high reward**, we increase the probability of all actions taken in that trajectory (make the "good" actions more likely).
    
- If a trajectory resulted in a **low reward**, we decrease the probability of those actions.
    

---

## 4. Practical Implementation Challenges

Policy Gradients are mathematically elegant but suffer from high **variance**.

- **Credit Assignment:** If a trajectory is long, and only one action was "bad" but the rest were "good," the algorithm might still penalize all of them if the total reward was low.
    
- **Causality:** Rewards from the past should not affect the probability of actions in the future. We can improve the gradient by only considering rewards _after_ the action was taken (Reward-to-go).
    
- **Baselines:** To reduce variance, we subtract a "baseline" (usually the state-value $V(\mathbf{s})$) from the total reward. This tells the agent if the action was _better than average_, rather than just "good."
    

---

## 5. Summary Table: BC vs. Policy Gradients

|**Feature**|**Behavioral Cloning**|**Policy Gradients**|
|---|---|---|
|**Requires Expert?**|Yes|No (Only Reward)|
|**Learning Style**|Supervised|Reinforcement|
|**Main Issue**|Distribution Shift|High Variance|
|**Use Case**|Starting from a "warm" state|Learning from scratch|

---

Would you like me to continue with **Lecture 3**, which dives deeper into the **Variance Reduction** techniques and the **Actor-Critic** architectures that bridge these two methods?