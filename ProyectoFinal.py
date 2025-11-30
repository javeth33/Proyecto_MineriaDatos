import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.stats import norm
import warnings
from datetime import datetime

# Ignorar advertencias para una salida más limpia
warnings.filterwarnings('ignore')


class EMAnalyzerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Analizador de Mezcla Gaussiana (EM) + PCA")
        self.geometry("1200x700")

        # Estilo
        self.style = ttk.Style(self)
        self.style.theme_use('clam')
        self.configure(bg='#2E2E2E')
        self.style.configure('.', background='#2E2E2E', foreground='white')
        self.style.configure('TButton', padding=6, relief="flat",
                             background="#007ACC", foreground="white")
        self.style.map('TButton', background=[('active', '#005F9E')])
        self.style.configure('TFrame', background='#3C3C3C')
        self.style.configure('TLabel', background='#3C3C3C',
                             foreground='white', font=('Helvetica', 10))
        self.style.configure('Header.TLabel', font=('Helvetica', 12, 'bold'))
        self.style.configure('TEntry', fieldbackground='#555',
                             foreground='white', insertbackground='white')
        self.style.configure('TCheckbutton', background='#3C3C3C',
                             foreground='white')
        self.style.configure('TRadiobutton', background='#3C3C3C',
                             foreground='white')
        
        # Configuración para que la tabla se vea oscura
        self.style.configure("Treeview",
                             background="#2E2E2E",
                             foreground="white",
                             fieldbackground="#2E2E2E",
                             borderwidth=0)
        
        self.style.map('Treeview', 
                       background=[('selected', '#007ACC')],
                       foreground=[('selected', 'white')])

        # --- Datos ---
        self.df = None        # Datos cargados para análisis
        self.data = None      # Columna seleccionada para EM
        self.param_history = []

        # Variables para validación externa
        self.val_df = None    # DataFrame del archivo de validación
        self.val_filename = "" # Nombre del archivo de validación

        # para PCA
        self.df_num = None
        self.pca_explained = None
        self.pca_cum_explained = None
        self.pca_scores = None
        self.pca_cov_matrix = None

        # para clasificador
        self.last_em_params = None
        self.classification_df = None

        # --- Layout Principal ---
        main_frame = ttk.Frame(self, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)

        # --- Panel de Control (Izquierda) ---
        control_panel = ttk.Frame(main_frame, padding="10", style='TFrame')
        control_panel.grid(row=0, column=0, sticky="nswe", padx=(0, 10))
        self.create_control_widgets(control_panel)

        # --- Área de Gráfica (Derecha) ---
        plot_frame = ttk.Frame(main_frame, style='TFrame')
        plot_frame.grid(row=0, column=1, sticky="nswe")
        self.create_plot_widget(plot_frame)

    # ------------------------------------------------------------------
    #   PANEL DE CONTROL
    # ------------------------------------------------------------------
    def create_control_widgets(self, parent):
        """Crea todos los widgets del panel de control."""
        # 1. Sección de Datos
        data_frame = ttk.LabelFrame(parent, text="1. Carga de Datos", padding=10)
        data_frame.pack(fill=tk.X, pady=5)

        self.load_button = ttk.Button(data_frame, text="Cargar Archivo (Excel/CSV)",
                                      command=self.load_file)
        self.load_button.pack(fill=tk.X)

        self.file_label = ttk.Label(data_frame, text="Ningún archivo cargado.",
                                    wraplength=250)
        self.file_label.pack(pady=5)

        ttk.Label(data_frame, text="Variable a Analizar:").pack(anchor='w')
        self.column_selector = ttk.Combobox(data_frame, state="readonly")
        self.column_selector.pack(fill=tk.X)

        # 2. Sección de Configuración EM
        config_frame = ttk.LabelFrame(parent, text="2. Configuración del Algoritmo EM",
                                      padding=10)
        config_frame.pack(fill=tk.X, pady=5)

        ttk.Label(config_frame, text="Número de Iteraciones:").pack(anchor='w')
        self.iter_entry = ttk.Entry(config_frame)
        self.iter_entry.insert(0, "10")
        self.iter_entry.pack(fill=tk.X, pady=(0, 10))

        # 3. Ejecución y Visualización EM
        exec_frame = ttk.LabelFrame(parent, text="3. Ejecución y Visualización EM",
                                    padding=10)
        exec_frame.pack(fill=tk.X, pady=5)

        self.run_button = ttk.Button(exec_frame, text="EJECUTAR ANÁLISIS EM",
                                     command=self.run_analysis)
        self.run_button.pack(fill=tk.X, ipady=5, pady=5)

        self.show_initial_state = tk.BooleanVar(value=True)
        ttk.Checkbutton(exec_frame, text="Mostrar estado inicial (Iter 1)",
                        variable=self.show_initial_state).pack(anchor='w')

        self.annotate_params = tk.BooleanVar(value=True)
        ttk.Checkbutton(exec_frame, text="Anotar parámetros en gráfica",
                        variable=self.annotate_params).pack(anchor='w')

        self.history_button = ttk.Button(exec_frame,
                                         text="Ver Evolución de Parámetros",
                                         command=self.plot_param_history,
                                         state="disabled")
        self.history_button.pack(fill=tk.X, pady=5)

        # 4. Sección PCA
        pca_frame = ttk.LabelFrame(parent, text="4. Análisis de Componentes Principales (PCA)",
                                   padding=10)
        pca_frame.pack(fill=tk.X, pady=5)

        self.pca_button = ttk.Button(pca_frame,
                                     text="Calcular PCA (todas las variables numéricas)",
                                     command=self.run_pca)
        self.pca_button.pack(fill=tk.X, pady=(0, 5))

        self.pca_var_button = ttk.Button(pca_frame,
                                         text="Ver Varianza Explicada",
                                         command=self.show_pca_variance_window,
                                         state="disabled")
        self.pca_var_button.pack(fill=tk.X, pady=2)

        self.pca_cov_button = ttk.Button(pca_frame,
                                         text="Ver Matriz de Covarianza (PCs)",
                                         command=self.show_pca_cov_window,
                                         state="disabled")
        self.pca_cov_button.pack(fill=tk.X, pady=2)

        # 5. Clasificador
        classifier_frame = ttk.LabelFrame(parent,
                                          text="5. Clasificador de diagnóstico (EM)",
                                          padding=10)
        classifier_frame.pack(fill=tk.X, pady=5)

        self.classifier_button = ttk.Button(
            classifier_frame,
            text="Abrir Clasificador de Diagnóstico (EM)",
            command=self.open_classifier_window,
            state="disabled"
        )
        self.classifier_button.pack(fill=tk.X)

        # 6. Resultados EM
        results_frame = ttk.LabelFrame(parent, text="6. Parámetros Finales EM",
                                       padding=10)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.results_text = tk.Text(results_frame, height=6, width=40,
                                    state="disabled", bg="#1E1E1E",
                                    fg="white", relief="flat")
        self.results_text.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    #   PLOT PRINCIPAL (EM)
    # ------------------------------------------------------------------
    def create_plot_widget(self, parent):
        """Crea el widget de la gráfica Matplotlib."""
        self.fig = Figure(figsize=(8, 6), dpi=100, facecolor='#3C3C3C')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#2E2E2E')
        self.ax.tick_params(axis='x', colors='white')
        self.ax.tick_params(axis='y', colors='white')
        self.ax.spines['bottom'].set_color('white')
        self.ax.spines['left'].set_color('white')
        self.ax.spines['top'].set_color('none')
        self.ax.spines['right'].set_color('none')
        self.ax.xaxis.label.set_color('white')
        self.ax.yaxis.label.set_color('white')
        self.ax.title.set_color('white')

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.draw()

    # ------------------------------------------------------------------
    #   CARGA DE ARCHIVO
    # ------------------------------------------------------------------
    def load_file(self):
        """Abre un diálogo para cargar un archivo y actualiza la UI."""
        filepath = filedialog.askopenfilename(
            filetypes=[("Archivos de Datos", "*.xlsx *.csv"),
                       ("Todos los archivos", "*.*")]
        )
        if not filepath:
            return

        try:
            if filepath.endswith('.csv'):
                self.df = pd.read_csv(filepath)
            else:
                self.df = pd.read_excel(filepath)

            self.file_label.config(text=filepath.split('/')[-1])
            numeric_cols = self.df.select_dtypes(include=np.number).columns.tolist()
            self.column_selector['values'] = numeric_cols
            if numeric_cols:
                self.column_selector.set(numeric_cols[0])

            messagebox.showinfo("Éxito",
                                "Archivo cargado y columnas numéricas identificadas.")
        except Exception as e:
            messagebox.showerror("Error de Carga",
                                 f"No se pudo cargar el archivo:\n{e}")
            self.df = None
            self.file_label.config(text="Error al cargar.")
            self.column_selector['values'] = []

    # ------------------------------------------------------------------
    #   EM
    # ------------------------------------------------------------------
    def run_analysis(self):
        """Valida las entradas y ejecuta el algoritmo EM."""
        if self.df is None:
            messagebox.showwarning("Advertencia",
                                   "Por favor, carga un archivo de datos primero.")
            return

        column = self.column_selector.get()
        if not column:
            messagebox.showwarning("Advertencia",
                                   "Por favor, selecciona una variable a analizar.")
            return

        try:
            n_iterations = int(self.iter_entry.get())
            if n_iterations < 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Advertencia",
                                   "El número de iteraciones debe ser un entero no negativo.")
            return

        self.data = self.df[column].dropna()

        # --- Ejecución del Algoritmo ---
        self.em_gmm(n_iterations)
        self.history_button.config(state="normal")

    def em_gmm(self, n_iterations):
        """Implementa el algoritmo EM y actualiza las gráficas."""
        self.param_history = []

        # 1. Inicialización de parámetros (Automática)
        mu1, mu2 = np.percentile(self.data, [25, 75])
        sigma1, sigma2 = np.std(self.data), np.std(self.data)
        pi1, pi2 = 0.5, 0.5

        initial_params = (mu1, sigma1, pi1, mu2, sigma2, pi2)
        self.param_history.append((mu1, sigma1, mu2, sigma2))

        if self.show_initial_state.get():
            self.plot_em_results(initial_params, 0, title_suffix=" (Inicial)")

        # 2. Bucle de Iteraciones
        for _ in range(n_iterations):
            # E-Step
            likelihood1 = norm.pdf(self.data, mu1, sigma1)
            likelihood2 = norm.pdf(self.data, mu2, sigma2)
            denominator = pi1 * likelihood1 + pi2 * likelihood2
            denominator[denominator == 0] = np.finfo(float).eps
            resp1 = (pi1 * likelihood1) / denominator
            resp2 = (pi2 * likelihood2) / denominator

            # M-Step
            sum_resp1 = np.sum(resp1)
            sum_resp2 = np.sum(resp2)
            mu1 = np.sum(resp1 * self.data) / sum_resp1
            mu2 = np.sum(resp2 * self.data) / sum_resp2
            sigma1 = np.sqrt(np.sum(resp1 * (self.data - mu1) ** 2) / sum_resp1)
            sigma2 = np.sqrt(np.sum(resp2 * (self.data - mu2) ** 2) / sum_resp2)
            pi1 = sum_resp1 / len(self.data)
            pi2 = sum_resp2 / len(self.data)

            self.param_history.append((mu1, sigma1, mu2, sigma2))

        final_params = (mu1, sigma1, pi1, mu2, sigma2, pi2)

        self.last_em_params = {
            "mu1": mu1, "sigma1": sigma1, "pi1": pi1,
            "mu2": mu2, "sigma2": sigma2, "pi2": pi2
        }

        self.classifier_button.config(state="normal")

        # 3. Mostrar resultados finales
        self.plot_em_results(final_params, n_iterations, title_suffix=" (Final)")
        self.update_results_text(final_params)

    def plot_em_results(self, params, iteration, title_suffix=""):
        """Dibuja los resultados del EM en el canvas de la UI."""
        mu1, sigma1, pi1, mu2, sigma2, pi2 = params
        self.ax.clear()

        # Histograma
        self.ax.hist(self.data, bins=30, density=True, color='#007ACC',
                     alpha=0.6, label=f"Datos '{self.data.name}'")

        # Curvas
        x = np.linspace(self.data.min(), self.data.max(), 1000)
        pdf1 = norm.pdf(x, mu1, sigma1)
        pdf2 = norm.pdf(x, mu2, sigma2)

        self.ax.plot(x, pi1 * pdf1, 'c--', label=f'N1 (Iter {iteration})')
        self.ax.plot(x, pi2 * pdf2, 'r:', label=f'N2 (Iter {iteration})')
        self.ax.plot(x, pi1 * pdf1 + pi2 * pdf2, 'g-', linewidth=2,
                     label=f'Mezcla (Iter {iteration})')

        # Anotaciones
        if self.annotate_params.get():
            self.ax.text(mu1,
                         pi1 * norm.pdf(mu1, mu1, sigma1),
                         f'μ₁={mu1:.2f}\nσ₁={sigma1:.2f}\nπ₁={pi1:.2f}',
                         ha='center', color='cyan',
                         bbox=dict(facecolor='black', alpha=0.5,
                                   boxstyle='round,pad=0.3'))
            self.ax.text(mu2,
                         pi2 * norm.pdf(mu2, mu2, sigma2),
                         f'μ₂={mu2:.2f}\nσ₂={sigma2:.2f}\nπ₂={pi2:.2f}',
                         ha='center', color='lightcoral',
                         bbox=dict(facecolor='black', alpha=0.5,
                                   boxstyle='round,pad=0.3'))

        self.ax.set_title(f'Resultado del Algoritmo EM{title_suffix}',
                          color='white')
        self.ax.set_xlabel(f'Valor ({self.data.name})', color='white')
        self.ax.set_ylabel('Densidad', color='white')
        legend = self.ax.legend()
        plt.setp(legend.get_texts(), color='white')
        legend.get_frame().set_facecolor('#3C3C3C')
        legend.get_frame().set_edgecolor('none')

        self.fig.tight_layout()
        self.canvas.draw()

    def update_results_text(self, params):
        """Actualiza el cuadro de texto con los parámetros finales."""
        mu1, sigma1, pi1, mu2, sigma2, pi2 = params
        text = (
            f"Componente 1:\n"
            f"  μ₁ = {mu1:.4f}\n"
            f"  σ₁ = {sigma1:.4f}\n"
            f"  π₁ = {pi1:.4f}\n\n"
            f"Componente 2:\n"
            f"  μ₂ = {mu2:.4f}\n"
            f"  σ₂ = {sigma2:.4f}\n"
            f"  π₂ = {pi2:.4f}"
        )
        self.results_text.config(state="normal")
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, text)
        self.results_text.config(state="disabled")

    def plot_param_history(self):
        """Crea una nueva ventana para mostrar la evolución de los parámetros."""
        if not self.param_history:
            return

        history_window = tk.Toplevel(self)
        history_window.title("Evolución de Parámetros")
        history_window.geometry("800x600")
        history_window.configure(bg='#2E2E2E')

        fig = Figure(figsize=(8, 6), dpi=100, facecolor='#3C3C3C')
        ax1 = fig.add_subplot(2, 1, 1)
        ax2 = fig.add_subplot(2, 1, 2)

        history = np.array(self.param_history)
        iterations = range(len(history))

        ax1.plot(iterations, history[:, 0], 'c-o', label='μ₁')
        ax1.plot(iterations, history[:, 2], 'r-o', label='μ₂')
        ax1.set_title('Evolución de las Medias (μ)', color='white')
        ax1.set_ylabel('Valor de μ', color='white')

        ax2.plot(iterations, history[:, 1], 'c-o', label='σ₁')
        ax2.plot(iterations, history[:, 3], 'r-o', label='σ₂')
        ax2.set_title('Evolución de las Desviaciones Estándar (σ)', color='white')
        ax2.set_xlabel('Iteración', color='white')
        ax2.set_ylabel('Valor de σ', color='white')

        for ax in (ax1, ax2):
            ax.set_facecolor('#2E2E2E')
            ax.tick_params(axis='x', colors='white')
            ax.tick_params(axis='y', colors='white')
            ax.grid(True, linestyle='--', alpha=0.3)
            legend = ax.legend()
            plt.setp(legend.get_texts(), color='white')
            legend.get_frame().set_facecolor('#3C3C3C')

        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=history_window)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas.draw()

    # ------------------------------------------------------------------
    #   PCA
    # ------------------------------------------------------------------
    def run_pca(self):
        """Calcula PCA sobre TODAS las variables numéricas (quitando IDs)."""
        if self.df is None:
            messagebox.showwarning("Advertencia",
                                   "Primero carga un archivo para poder hacer PCA.")
            return

        df_num = self.df.select_dtypes(include=[np.number]).copy()
        id_like = [c for c in df_num.columns if "id" in str(c).lower()]
        df_num.drop(columns=id_like, inplace=True, errors="ignore")

        if df_num.empty:
            messagebox.showwarning("Advertencia",
                                   "No se encontraron columnas numéricas válidas.")
            return

        self.df_num = df_num

        X = df_num.to_numpy(dtype=float)
        vars_ = X.var(axis=0, ddof=1)
        keep = vars_ > 0
        X = X[:, keep]

        if X.shape[1] == 0:
            messagebox.showwarning("Advertencia",
                                   "Las variables numéricas tienen varianza cero.")
            return

        mu = X.mean(axis=0)
        sigma = X.std(axis=0, ddof=1)
        Z = (X - mu) / sigma

        R = np.corrcoef(Z, rowvar=False)
        eigvals_pca, eigvecs_pca = np.linalg.eigh(R)
        idx = np.argsort(eigvals_pca)[::-1]
        eigvals_pca = eigvals_pca[idx].real
        eigvecs_pca = eigvecs_pca[:, idx].real

        explained_var = eigvals_pca / eigvals_pca.sum()
        cum_explained = np.cumsum(explained_var)

        scores = Z @ eigvecs_pca
        cov_pc = np.cov(scores, rowvar=False)

        self.pca_explained = explained_var
        self.pca_cum_explained = cum_explained
        self.pca_scores = scores
        self.pca_cov_matrix = cov_pc

        self.pca_var_button.config(state="normal")
        self.pca_cov_button.config(state="normal")

        messagebox.showinfo("PCA completado",
                            "Se calculó PCA sobre todas las variables numéricas.\n"
                            "Ahora puedes ver la varianza explicada y la matriz de covarianza.")

    def show_pca_variance_window(self):
        if self.pca_explained is None:
            return

        win = tk.Toplevel(self)
        win.title("Varianza explicada por cada componente")
        win.geometry("500x400")
        win.configure(bg='#2E2E2E')

        text = tk.Text(win, bg='#001933', fg='white',
                       insertbackground='white',
                       font=('Courier New', 11), relief='flat')
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        text.insert(tk.END, "... 2. Análisis de Componentes Principales ...\n\n")
        text.insert(tk.END, "Varianza explicada por cada componente:\n")

        n_to_show = min(9, len(self.pca_explained))
        for i in range(n_to_show):
            ev = self.pca_explained[i]
            cev = self.pca_cum_explained[i]
            perc = max(0.0, ev * 100)
            cperc = max(0.0, cev * 100)
            text.insert(
                tk.END,
                f"Componente principal {i+1:2d}: {perc:5.2f}%   (Acum: {cperc:5.2f}%)\n"
            )
        text.config(state='disabled')

    def show_pca_cov_window(self):
        if self.pca_cov_matrix is None:
            return

        cov = self.pca_cov_matrix
        n = cov.shape[0]

        win = tk.Toplevel(self)
        win.title("Matriz de covarianza (Nuevas variables PCA)")
        win.geometry("700x450")
        win.configure(bg='#2E2E2E')

        text = tk.Text(win, bg='#001933', fg='white',
                        insertbackground='white',
                        font=('Courier New', 10), relief='flat')
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        text.insert(tk.END, "... 3. Matriz de covarianza (Nuevas variables PCA) ...\n")
        text.insert(tk.END,
                    "Esta matriz muestra que las nuevas variables (Componentes "
                    "Principales) casi no están correlacionadas entre sí.\n")
        text.insert(tk.END,
                    "La diagonal muestra la varianza de cada componente.\n\n")

        header = "      " + "".join([f"PC{i+1:>8d}" for i in range(n)]) + "\n"
        text.insert(tk.END, header)

        for i in range(n):
            row_vals = "".join([f"{cov[i, j]:8.4f}" for j in range(n)])
            line = f"PC{i+1:<3d} {row_vals}\n"
            text.insert(tk.END, line)
        text.config(state='disabled')

    # ------------------------------------------------------------------
    #   CLASIFICADOR DE DIAGNÓSTICO
    # ------------------------------------------------------------------
    def open_classifier_window(self):
        """Abre una ventana tipo 'Clasificador de diagnóstico'."""
        if self.last_em_params is None or self.data is None:
            messagebox.showwarning(
                "Clasificador",
                "Primero ejecuta el análisis EM sobre alguna variable."
            )
            return

        # Cálculo de clasificación
        x_vals = self.data.values
        p = self.last_em_params
        mu1, s1, pi1 = p["mu1"], p["sigma1"], p["pi1"]
        mu2, s2, pi2 = p["mu2"], p["sigma2"], p["pi2"]

        pdf1 = norm.pdf(x_vals, mu1, s1)
        pdf2 = norm.pdf(x_vals, mu2, s2)
        mix = pi1 * pdf1 + pi2 * pdf2
        denom = mix.copy()
        denom[denom == 0] = np.finfo(float).eps
        post1 = (pi1 * pdf1) / denom
        post2 = (pi2 * pdf2) / denom

        diag = np.where(post1 >= post2, "B", "M")
        clase = np.where(post1 >= post2,
                         "Benigno (Cian)",
                         "Maligno (Lila)")

        df_cls = pd.DataFrame({
            "Indice": np.arange(1, len(x_vals) + 1),
            "Valor_PC": x_vals,
            "Coord_X": x_vals,
            "Coord_Y": mix,
            "Diagnostico": diag,
            "Clase": clase
        })
        self.classification_df = df_cls

        # ---- Ventana ----
        win = tk.Toplevel(self)
        win.title("Clasificador de diagnóstico")
        win.geometry("1000x650")
        win.configure(bg='#202336')

        params_frame = tk.Frame(win, bg='#202336')
        params_frame.pack(fill=tk.X, padx=10, pady=10)

        title_lbl = tk.Label(params_frame,
                             text="Parámetros del modelo (obtenidos de EM)",
                             bg='#202336', fg='white',
                             font=('Helvetica', 13, 'bold'))
        title_lbl.pack(anchor='w', pady=(0, 8))

        # Fila 1: Benigna
        f1 = tk.Frame(params_frame, bg='#1a2c3a')
        f1.pack(fill=tk.X, pady=3)
        tk.Label(f1, text="Normal benigna (Cian)",
                 bg='#1a2c3a', fg='#00ffff',
                 font=('Helvetica', 10, 'bold')).grid(row=0, column=0,
                                                      padx=10, pady=3, sticky='w')
        tk.Label(f1, text=f"Media: {mu1:.4f}",
                 bg='#1a2c3a', fg='white').grid(row=0, column=1, padx=10)
        tk.Label(f1, text=f"Desv. Std: {s1:.4f}",
                 bg='#1a2c3a', fg='white').grid(row=0, column=2, padx=10)
        tk.Label(f1, text=f"Peso (π₁): {pi1:.4f}",
                 bg='#1a2c3a', fg='white').grid(row=0, column=3, padx=10)

        # Fila 2: Maligna
        f2 = tk.Frame(params_frame, bg='#301a34')
        f2.pack(fill=tk.X, pady=3)
        tk.Label(f2, text="Normal maligna (Lila)",
                 bg='#301a34', fg='#ff66ff',
                 font=('Helvetica', 10, 'bold')).grid(row=0, column=0,
                                                      padx=10, pady=3, sticky='w')
        tk.Label(f2, text=f"Media: {mu2:.4f}",
                 bg='#301a34', fg='white').grid(row=0, column=1, padx=10)
        tk.Label(f2, text=f"Desv. Std: {s2:.4f}",
                 bg='#301a34', fg='white').grid(row=0, column=2, padx=10)
        tk.Label(f2, text=f"Peso (π₂): {pi2:.4f}",
                 bg='#301a34', fg='white').grid(row=0, column=3, padx=10)
        
        # Totales
        count_b = len(df_cls[df_cls["Diagnostico"] == "B"])
        count_m = len(df_cls[df_cls["Diagnostico"] == "M"])
        total_regs = len(df_cls)

        f_counts = tk.Frame(params_frame, bg='#202336')
        f_counts.pack(fill=tk.X, pady=(10, 5))

        tk.Label(f_counts, text=f"Total Benignos (B): {count_b}",
                 bg='#202336', fg='#00ffff', 
                 font=('Helvetica', 11, 'bold')).pack(side='left', padx=(10, 20))

        tk.Label(f_counts, text=f"Total Malignos (M): {count_m}",
                 bg='#202336', fg='#ff66ff', 
                 font=('Helvetica', 11, 'bold')).pack(side='left', padx=(0, 20))

        tk.Label(f_counts, text=f"Total registros: {total_regs}",
                 bg='#202336', fg='white', 
                 font=('Helvetica', 10)).pack(side='left', padx=0)

        # Botones
        top_btns = tk.Frame(params_frame, bg='#202336')
        top_btns.pack(fill=tk.X, pady=(8, 0))
        
        ttk.Button(top_btns, text="Descargar Excel",
                   command=self.export_classification_excel).pack(
            side='left', padx=5)

        # --- BOTÓN PARA VALIDAR CON ARCHIVO EXTERNO ---
        ttk.Button(top_btns, text="Cargar Archivo y Comparar",
                   command=self.open_validation_tool).pack(side='left', padx=5)
        # ----------------------------------------------

        ttk.Button(top_btns, text="Cerrar",
                   command=win.destroy).pack(side='right', padx=5)

        # Tabla
        table_frame = tk.Frame(win, bg='#202336')
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 10))

        cols = ("Indice", "Valor_PC", "Coord_X", "Coord_Y",
                "Diagnostico", "Clase")
        tree = ttk.Treeview(table_frame, columns=cols, show="headings")
        tree.pack(fill=tk.BOTH, expand=True, side='left')

        headings = ["Índice", "Valor PC", "Coord X", "Coord Y (Densidad)",
                    "Diagnóstico", "Clase"]
        for c, h in zip(cols, headings):
            tree.heading(c, text=h)
            tree.column(c, anchor='center', width=120)

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical",
                                  command=tree.yview)
        scrollbar.pack(side='right', fill='y')
        tree.configure(yscrollcommand=scrollbar.set)

        for _, row in df_cls.iterrows():
            tree.insert("", tk.END, values=list(row.values))

    def export_classification_excel(self):
        if self.classification_df is None or self.classification_df.empty:
            messagebox.showwarning("Exportar",
                                   "No hay resultados de clasificación para exportar.")
            return

        filepath = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Archivo Excel", "*.xlsx"),
                       ("Todos los archivos", "*.*")]
        )
        if not filepath:
            return

        try:
            self.classification_df.to_excel(filepath, index=False)
            messagebox.showinfo("Exportar",
                                f"Archivo guardado correctamente:\n{filepath}")
        except Exception as e:
            messagebox.showerror("Exportar",
                                 f"No se pudo guardar el archivo:\n{e}")

    # ------------------------------------------------------------------
    #   HERRAMIENTA DE VALIDACIÓN (CON ARCHIVO EXTERNO)
    # ------------------------------------------------------------------
    def open_validation_tool(self):
        """Abre una ventana para cargar un archivo externo y validar."""
        if self.classification_df is None:
            return

        # Resetear variables de validación
        self.val_df = None
        self.val_filename = ""

        val_win = tk.Toplevel(self)
        val_win.title("Validación Externa")
        val_win.geometry("450x350")
        val_win.configure(bg='#2E2E2E')

        tk.Label(val_win, text="1. Carga el archivo con las respuestas REALES:",
                 bg='#2E2E2E', fg='white', font=('Helvetica', 10, 'bold')).pack(pady=(15, 5))
        
        lbl_status = tk.Label(val_win, text="No se ha cargado archivo.", 
                              bg='#2E2E2E', fg='gray')
        lbl_status.pack()

        # Combobox y Botón Comparar (se definen antes para poder configurarlos luego)
        tk.Label(val_win, text="2. Selecciona la columna con el Diagnóstico Real:",
                 bg='#2E2E2E', fg='white', font=('Helvetica', 10, 'bold')).pack(pady=(20, 5))
        
        col_var = tk.StringVar()
        combo_cols = ttk.Combobox(val_win, textvariable=col_var, state="disabled")
        combo_cols.pack(pady=5)

        btn_compare = ttk.Button(val_win, text="Comparar y Generar Reporte", 
                                 state="disabled")
        btn_compare.pack(pady=20)

        def load_validation_file():
            path = filedialog.askopenfilename(
                filetypes=[("Archivos de Datos", "*.xlsx *.csv"), ("Todos", "*.*")]
            )
            if not path: return
            
            try:
                if path.endswith('.csv'):
                    temp_df = pd.read_csv(path)
                else:
                    temp_df = pd.read_excel(path)
                
                # Advertencia de longitud
                if len(temp_df) != len(self.classification_df):
                    messagebox.showwarning("Advertencia de Tamaño", 
                        f"El archivo cargado tiene {len(temp_df)} filas, pero el análisis tiene {len(self.classification_df)}.\n"
                        "Se compararán solo las filas coincidentes (índice por índice).")

                self.val_df = temp_df
                self.val_filename = path.split("/")[-1]
                
                lbl_status.config(text=f"Cargado: {self.val_filename}", fg='#00ff00')
                
                # Actualizar combo
                cols = self.val_df.columns.tolist()
                combo_cols.config(values=cols, state="readonly")
                if cols: combo_cols.current(0)
                btn_compare.config(state="normal", command=lambda: do_compare(val_win))

            except Exception as e:
                messagebox.showerror("Error", f"No se pudo leer el archivo:\n{e}")

        ttk.Button(val_win, text="Cargar Archivo (Excel/CSV)", 
                   command=load_validation_file).pack(pady=5, after=lbl_status)

        def do_compare(window):
            real_col = col_var.get()
            if not real_col: return
            self.calculate_accuracy(real_col, window)

    def calculate_accuracy(self, real_col_name, parent_window):
        """Calcula métricas usando el archivo externo cargado."""
        try:
            # Aseguramos índices alineados
            df_pred = self.classification_df.reset_index(drop=True)
            df_real = self.val_df.reset_index(drop=True)

            # Cortar al tamaño mínimo para evitar errores
            min_len = min(len(df_pred), len(df_real))
            df_pred = df_pred.iloc[:min_len]
            df_real = df_real.iloc[:min_len]

            # Obtener columnas
            y_real = df_real[real_col_name].astype(str).str.upper().str.strip().str[0]
            y_pred = df_pred["Diagnostico"].values 

            TP, TN, FP, FN = 0, 0, 0, 0
            
            for real, pred in zip(y_real, y_pred):
                if real == 'M' and pred == 'M': TP += 1
                elif real == 'B' and pred == 'B': TN += 1
                elif real == 'B' and pred == 'M': FP += 1
                elif real == 'M' and pred == 'B': FN += 1
            
            total = TP + TN + FP + FN
            correctos = TP + TN
            errores = FP + FN
            accuracy = (correctos / total) * 100 if total > 0 else 0

            # --- NUEVO: Cálculo de porcentajes para TP y TN ---
            pct_tp = (TP / total * 100) if total > 0 else 0
            pct_tn = (TN / total * 100) if total > 0 else 0
            # --------------------------------------------------
            
            # Reporte
            fecha_hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            archivo_raiz = self.file_label.cget("text") 

            reporte_txt = (
                f"REPORTE DE VALIDACIÓN DE MODELO EM\n"
                f"--- RESULTADOS DE EXACTITUD ---\n"
                f"Fecha comparación:   {fecha_hora}\n"
                f"Archivo analizado:   {archivo_raiz}\n"
                f"Archivo Verificado:  {self.val_filename}\n"
                f"Columna Real usada:  {real_col_name}\n"
                f"----------------------------------------\n\n"
                f"TOTAL REGISTROS COMPARADOS:. {total}\n"
                f"COINCIDENCIAS (Correctos):.. {correctos}\n"
                f"DISCREPANCIAS (Errores):.... {errores}\n\n"
                f">>> EXACTITUD:............. {accuracy:.2f} %\n\n"
                f"----------------------------------------\n"
                f"Detalle (Asumiendo M=Positivo, B=Negativo):\n"
                f"Verdadero positivo (M correctos):  {TP} ({pct_tp:.2f}%)\n"
                f"Verdadero negativo (B correctos):  {TN} ({pct_tn:.2f}%)\n"
                f"Falso positivo (B predicho como M): {FP}\n"
                f"Falso negativo (M predicho como B): {FN}\n"
            )

            save_path = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Archivo de Texto", "*.txt")],
                title="Guardar Reporte",
                initialfile=f"reporte_validacion_{datetime.now().strftime('%H%M%S')}.txt"
            )

            if save_path:
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write(reporte_txt)
                
                messagebox.showinfo("Reporte Generado", 
                                    f"El reporte se guardó en:\n{save_path}")
                parent_window.destroy()

        except Exception as e:
            messagebox.showerror("Error", f"No se pudo comparar:\n{e}")


if __name__ == "__main__":
    app = EMAnalyzerApp()
    app.mainloop()