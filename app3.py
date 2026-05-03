import streamlit as st
import sympy as sp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Logic Class: HybridSolver ---
class HybridSolver:
    def __init__(self, func_str):
        self.func_str = func_str
        self.error_msg = ""
        self.valid = True
        self.x = sp.symbols('x')
        try:
            # Correcting the parsing logic and imports
            from sympy.parsing.sympy_parser import (
                parse_expr, 
                standard_transformations, 
                implicit_multiplication_application, 
                convert_xor
            )
            transformations = (standard_transformations + (implicit_multiplication_application, convert_xor))
            
            self.expr = parse_expr(func_str, transformations=transformations)
            self.d_expr = sp.diff(self.expr, self.x)
            
            # Numeric conversion
            self.f_num = sp.lambdify(self.x, self.expr, "numpy")
            self.df_num = sp.lambdify(self.x, self.d_expr, "numpy")
        except Exception as e:
            self.valid = False
            self.error_msg = f"Invalid Function: {str(e)}"

    def f(self, val):
        return self.f_num(val)

    def df(self, val):
        return self.df_num(val)

    def solve(self, a, b, tol, max_iter=50):
        try:
            fa, fb = float(self.f(a)), float(self.f(b))
        except Exception as e:
            return None, f"Calculation Error at bounds: {e}"

        if fa * fb > 0:
            return None, "Bisection Error: f(a) and f(b) must have opposite signs."
        
        history = []
        curr_a, curr_b = float(a), float(b)
        xn = (curr_a + curr_b) / 2.0
        
        for i in range(max_iter):
            try:
                fxn = float(self.f(xn))
                dfxn = float(self.df(xn))
            except Exception:
                return xn, pd.DataFrame(history)
            
            error = abs(fxn)
            method = "Bisection"
            decision = "Bracketing Search"
            
            # Try Newton-Raphson step
            if abs(dfxn) > 1e-10:
                x_newton = xn - fxn / dfxn
                # If Newton step is within brackets, use it
                if curr_a < x_newton < curr_b:
                    xn = x_newton
                    method = "Newton-Raphson"
                    decision = "Switched to Newton (In-bounds)"
            
            history.append({
                "Iteration": i + 1,
                "Current Root Estimate": xn,
                "Function Value f(x)": fxn,
                "Error Estimate": error,
                "Method": method,
                "Decision Logic": decision
            })

            if error < tol:
                return xn, pd.DataFrame(history)

            # Update brackets if Newton wasn't used
            if "Newton" not in decision:
                if fa * fxn < 0:
                    curr_b = xn
                else:
                    curr_a = xn
                    fa = fxn
                xn = (curr_a + curr_b) / 2.0
            
        return xn, pd.DataFrame(history)

# --- Page Config ---
st.set_page_config(page_title="Hybrid Root Finder", page_icon="🧮", layout="wide")

st.title("🧮 Hybrid Root-Finding Solver")
st.markdown("""
**Designed for Covenant University Project** This tool demonstrates the **Adaptive Switching Logic** between the *Newton-Raphson Method* (Fast) and the *Bisection Method* (Reliable).
""")

# --- Sidebar Inputs ---
st.sidebar.header("1. Define Problem")
func_input = st.sidebar.text_input("Enter Function f(x):", value="x**3 - 2*x + 2")
st.sidebar.caption("Use Python syntax: e.g., `x**3` for $x^3$, `5*x` for $5x$")

st.sidebar.header("2. Set Interval")
col_a, col_b = st.sidebar.columns(2)
a_val = col_a.number_input("Start (a)", value=-2.0)
b_val = col_b.number_input("End (b)", value=1.0)

st.sidebar.header("3. Parameters")
tol = st.sidebar.number_input("Tolerance", value=1e-6, format="%.1e")

# --- Main Logic ---
if st.sidebar.button("Find Root"):
    solver = HybridSolver(func_input)
    
    if not solver.valid:
        st.error(solver.error_msg)
    else:
        root, history = solver.solve(a_val, b_val, tol)
        
        if history is None:
            st.error(root) # Error message returned in root position
        else:
            st.success(f"✅ Root Found: **{root:.8f}**")
            
            tab1, tab2 = st.tabs(["📈 Graphical Analysis", "📝 Step-by-Step Solution"])
            
            with tab1:
                st.subheader("Convergence Visualization")
                fig, ax = plt.subplots(figsize=(10, 5))
                
                # Plot Curve
                x_plot = np.linspace(a_val - 1, b_val + 1, 400)
                try:
                    y_plot = solver.f(x_plot)
                    ax.plot(x_plot, y_plot, label="f(x)", color='blue', alpha=0.6)
                    ax.axhline(0, color='black', linewidth=1)
                except:
                    st.warning("Could not plot full curve.")

                # Plot Iterations
                if not history.empty:
                    newton = history[history["Method"] == "Newton-Raphson"]
                    bisection = history[history["Method"] == "Bisection"]
                    
                    ax.scatter(newton["Current Root Estimate"], [0]*len(newton), color='green', s=50, label='Newton Step')
                    ax.scatter(bisection["Current Root Estimate"], [0]*len(bisection), color='red', marker='x', s=50, label='Bisection Step')
                    ax.scatter(root, 0, color='gold', s=150, edgecolors='black', label='Final Root', zorder=5)

                ax.legend()
                ax.grid(True, linestyle='--', alpha=0.5)
                st.pyplot(fig)
                st.info("🟢 Green Dots = Fast Newton Steps | 🔴 Red Crosses = Safe Bisection Steps")

            with tab2:
                st.subheader("Algorithmic Audit Trail")
                
                def style_decision(val):
                    if 'Switched' in str(val):
                        return 'color: red; font-weight: bold;'
                    return None

                try:
                    styled_df = history.style.format({
                        "Current Root Estimate": "{:.6f}",
                        "Function Value f(x)": "{:.2e}",
                        "Error Estimate": "{:.2e}"
                    }).map(style_decision, subset=['Decision Logic'])
                except AttributeError:
                    styled_df = history.style.format({
                        "Current Root Estimate": "{:.6f}",
                        "Function Value f(x)": "{:.2e}",
                        "Error Estimate": "{:.2e}"
                    }).applymap(style_decision, subset=['Decision Logic'])

                st.dataframe(styled_df, use_container_width=True)
                
                csv = history.to_csv(index=False).encode('utf-8')
                st.download_button("Download Audit Trail for Chapter 3", csv, "hybrid_audit.csv", "text/csv")

st.divider()
st.info(f"💡 **Terminal Tip:** To run this file, your terminal must be in: `{os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else 'the folder where you saved app3.py'}`")