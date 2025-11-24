import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import streamlit as st

def excess_demand(p):
    p1, p2, p3 = p
    if p1 <= 0 or p2 <= 0 or p3 <= 0:
        return np.zeros(3)
    x1 = p2/(p1+p3) + p3/(p1+p2)
    x2 = p1/(p2+p3) + p3/(p1+p2)
    x3 = p1/(p2+p3) + p2/(p1+p3)
    return np.array([x1-1, x2-1, x3-1])

def tatonnement_rhs(t, p, sigma):
    return sigma * excess_demand(p)

def simulate_tatonnement(sigma, p10, p20, p30, T, n_points):
    p0 = np.array([p10, p20, p30], dtype=float)
    t_eval = np.linspace(0.0, T, n_points)
    sol = solve_ivp(lambda t,y: tatonnement_rhs(t,y,sigma),
                    (0.0, T), p0, t_eval=t_eval,
                    rtol=1e-8, atol=1e-8)
    return sol.t, sol.y

def main():
    st.title("Three-good Walrasian Tâtonnement Dynamics")
    st.markdown(r'''
This app simulates the **Arrow–Hurwicz tâtonnement process** for a three-good
exchange economy with Koopmans–Leontief-type utilities.
''')

    st.sidebar.header("Model parameters")
    sigma = st.sidebar.slider("Adjustment speed σ", 0.01, 1.50, 0.25, 0.01)

    st.sidebar.subheader("Initial prices p(0)")
    p10 = st.sidebar.number_input("p1(0)", 0.10, 10.0, 3.0, 0.1)
    p20 = st.sidebar.number_input("p2(0)", 0.10, 10.0, 1.5, 0.1)
    p30 = st.sidebar.number_input("p3(0)", 0.10, 10.0, 3.5, 0.1)

    st.sidebar.subheader("Simulation settings")
    T = st.sidebar.slider("Time horizon T", 10.0, 200.0, 50.0, 5.0)
    n_points = st.sidebar.slider("Number of time grid points", 200, 3000, 800, 100)

    t, prices = simulate_tatonnement(sigma, p10, p20, p30, T, n_points)
    p1, p2, p3 = prices

    st.subheader("Price trajectories over time")
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(t, p1, label=r"$p_1(t)$")
    ax.plot(t, p2, label=r"$p_2(t)$")
    ax.plot(t, p3, label=r"$p_3(t)$")
    ax.set_xlabel("time")
    ax.set_ylabel("price")
    ax.set_title("Three-good tâtonnement price dynamics")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

if __name__ == "__main__":
    main()
