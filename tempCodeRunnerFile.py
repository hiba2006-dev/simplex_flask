from flask import Flask, render_template, request
import numpy as np
import os

# Initialisation de l’application Flask
app = Flask(__name__)

# ==============================
# 🔹 Classe pour l’algorithme du Simplexe
# ==============================
class Simplexe:
    def __init__(self, c, A, b):
        """
        Initialise le problème du simplexe sous la forme :
        Max c^T x  sous  A x <= b  et  x >= 0
        """
        # Conversion des entrées en tableaux NumPy (utile pour les opérations matricielles)
        self.c = np.array(c, dtype=float)
        self.A = np.array(A, dtype=float)
        self.b = np.array(b, dtype=float)
        
        # Vérification de la dimension de A
        if self.A.ndim != 2:
            raise ValueError("La matrice A doit être 2D")
        
        # Dimensions : m = nombre de contraintes, n = nombre de variables
        self.m, self.n = self.A.shape
        self.iterations = []  # Liste pour stocker les tableaux à chaque itération
        
    # ==============================
    # 🔹 Méthode principale de résolution
    # ==============================
    def solve(self):
        try:
            print(f"Dimensions: m={self.m}, n={self.n}")  # Debug
            
            # Construction du tableau du simplexe
            # (m+1) lignes (une pour la fonction objectif) et (n+m+1) colonnes (variables + écarts + RHS)
            tableau = np.zeros((self.m + 1, self.n + self.m + 1))
            
            # Ligne de la fonction objectif (on met -c car on maximise)
            tableau[0, :self.n] = -self.c
            
            # Ajout des contraintes avec variables d’écart (une par contrainte)
            for i in range(self.m):
                tableau[i + 1, :self.n] = self.A[i]         # Coefficients des variables
                tableau[i + 1, self.n + i] = 1              # Ajout de la variable d’écart
                tableau[i + 1, -1] = self.b[i]              # Terme constant (RHS)
            
            # Sauvegarde du premier tableau (état initial)
            self.iterations = [tableau.copy()]
            
            iteration_count = 0
            max_iterations = 100  # Sécurité pour éviter les boucles infinies
            
            # ==============================
            # 🔁 Boucle principale du simplexe
            # ==============================
            while iteration_count < max_iterations:
                iteration_count += 1
                
                # Si tous les coefficients de la fonction objectif sont >= 0, la solution est optimale
                if all(tableau[0, :-1] >= -1e-10):
                    break
                    
                # Trouver la colonne entrante (la plus négative)
                col_entrante = np.argmin(tableau[0, :-1])
                
                # Trouver la ligne sortante en utilisant le test du rapport minimum
                ratios = []
                for i in range(1, self.m + 1):
                    if tableau[i, col_entrante] > 1e-10:
                        ratio = tableau[i, -1] / tableau[i, col_entrante]
                        ratios.append(ratio)
                    else:
                        ratios.append(float('inf'))  # Pas de pivot possible
                
                # Si aucun pivot possible → solution non bornée
                if all(r == float('inf') for r in ratios):
                    break
                    
                # Ligne sortante (celle du plus petit rapport)
                ligne_sortante = np.argmin(ratios) + 1
                
                # Pivot (élément à normaliser)
                pivot = tableau[ligne_sortante, col_entrante]
                if abs(pivot) < 1e-10:
                    break  # Évite la division par zéro
                    
                # Normaliser la ligne du pivot
                tableau[ligne_sortante] /= pivot
                
                # Élimination des autres coefficients dans la colonne du pivot
                for i in range(self.m + 1):
                    if i != ligne_sortante:
                        factor = tableau[i, col_entrante]
                        tableau[i] -= factor * tableau[ligne_sortante]
                
                # Sauvegarder l’état actuel du tableau
                self.iterations.append(tableau.copy())
            
            # Retourner le tableau final
            return tableau
            
        except Exception as e:
            raise Exception(f"Erreur dans solve: {str(e)}")

# ==============================
# 🔹 Routes Flask
# ==============================

@app.route('/')
def accueil():
    """Page d’accueil du site"""
    return render_template('accueil.html')

@app.route('/index')
def index():
    """Page du formulaire de saisie"""
    return render_template('index.html')

@app.route('/solve', methods=['POST'])
def solve():
    """Traitement du formulaire et exécution du simplexe"""
    try:
        print("=== DÉBUT TRAITEMENT ===")
        
        # Récupération du nombre de variables et de contraintes
        num_vars = int(request.form.get('num_vars', 2))
        num_contraints = int(request.form.get('num_contraints', 2))
        print(f"Variables: {num_vars}, Contraintes: {num_contraints}")
        
        # Extraction des coefficients de la fonction objectif
        c = []
        for i in range(num_vars):
            coeff = request.form.get(f'c_{i}')
            if coeff is None:
                return f"Erreur: Coefficient c_{i} manquant"
            c.append(float(coeff))
        print(f"Fonction objectif c: {c}")
        
        # Extraction de la matrice A et du vecteur b
        A = []
        b = []
        for i in range(num_contraints):
            row = []
            for j in range(num_vars):
                coeff = request.form.get(f'A_{i}_{j}')
                if coeff is None:
                    return f"Erreur: Coefficient A_{i}_{j} manquant"
                row.append(float(coeff))
            A.append(row)
            
            # Terme constant
            b_val = request.form.get(f'b_{i}')
            if b_val is None:
                return f"Erreur: Terme constant b_{i} manquant"
            b.append(float(b_val))
        
        print(f"Matrice A: {A}")
        print(f"Vecteur b: {b}")
        
        # Vérifications de base
        if num_vars == 0:
            return "Erreur: Le nombre de variables doit être > 0"
        if num_contraints == 0:
            return "Erreur: Le nombre de contraintes doit être > 0"
        if len(A) != num_contraints:
            return f"Erreur: Nombre de lignes de A ({len(A)}) ne correspond pas au nombre de contraintes ({num_contraints})"
        
        # Lancer la résolution du simplexe
        simplex = Simplexe(c, A, b)
        final_tableau = simplex.solve()
        
        # Extraction de la solution optimale
        solution = {}
        for i in range(num_vars):
            solution[f'x{i+1}'] = 0
            # Vérifie si la variable est de base (colonne unité)
            for j in range(1, num_contraints + 1):
                if j < len(final_tableau) and i < len(final_tableau[j]):
                    if abs(final_tableau[j, i] - 1) < 1e-10:
                        solution[f'x{i+1}'] = final_tableau[j, -1]
                        break
        
        # Valeur optimale (dernier élément de la première ligne)
        valeur_optimale = final_tableau[0, -1]
        
        # Conversion des tableaux pour affichage dans le template HTML
        iterations_list = [iteration.tolist() for iteration in simplex.iterations]
        
        print(f"Solution trouvée: {solution}")
        print(f"Valeur optimale: {valeur_optimale}")
        print(f"Nombre d'itérations: {len(iterations_list)}")
        print("=== FIN TRAITEMENT ===")
        
        # Affichage des résultats
        return render_template(
            'results.html', 
            iterations=iterations_list,
            solution=solution,
            valeur_optimale=valeur_optimale,
            num_vars=num_vars,
            num_contraints=num_contraints
        )
                             
    except Exception as e:
        # Gestion d’erreur (affiche l’erreur dans la page)
        error_msg = f"Erreur lors de la résolution: {str(e)}"
        print(f"ERREUR: {error_msg}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return render_template('index.html', error=error_msg)

# ==============================
# 🔹 Point d’entrée du programme
# ==============================
if __name__ == '__main__':
    app.run(debug=True, port=5000)
