# Kinetic Momentum Engine

The Kinetic Momentum Engine (System 4) is a novel trading strategy for Kalshi sports markets that applies quantitative finance models to live sports data.

## The Math: Hawkes Processes
The engine uses a **Hawkes Process**, a self-exciting point process model traditionally used in High-Frequency Trading (HFT) to model order book dynamics. 

In this application, it models the "Kinetic Energy" (momentum) of a live game:
- **Base Intensity ($\mu$)**: The baseline rate at which a team scores.
- **Excitation ($\alpha$)**: The immediate jump in momentum when a team scores.
- **Decay ($\beta$)**: How quickly that momentum fades over time if no further scoring occurs.

When the momentum differential between the two teams crosses a critical threshold, the engine identifies a "Kinetic Momentum Spike" and executes a trade on the moneyline market.

## Why it Works
While Wall Street uses these models in highly efficient, saturated markets, applying them to retail-heavy sports prediction markets provides a unique mathematical edge. It allows the bot to react to momentum shifts faster and more accurately than human traders or basic statistical models.
