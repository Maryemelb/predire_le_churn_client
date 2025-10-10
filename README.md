# prédire le churn client.

## Aperçu du Projet
Ce projet a pour objectif de développer un modèle d’intelligence artificielle capable de prédire le churn client (désabonnement) pour une entreprise de télécommunications.

L’entreprise fait face à un taux élevé de départs de clients, ce qui impacte directement ses revenus et sa croissance. Le modèle vise à identifier à l’avance les clients susceptibles de se désabonner, afin de permettre à l’entreprise de mettre en place des actions de fidélisation ciblées.

Le dataset utilisé contient plusieurs types d’informations :

Données contractuelles (type et durée du contrat)

Données de service (offres souscrites, options supplémentaires)

Données démographiques (âge, ancienneté, localisation)

Données financières (historique de facturation et de paiement)

Grâce à une approche complète incluant le nettoyage des données, le prétraitement, l’entraînement et l’évaluation de modèles de machine learning, cette application fournit des prédictions précises du churn client, contribuant à l’optimisation des stratégies marketing et à la réduction des pertes de clients.


## fonctionnalités
-Charger et prétraiter le jeu de données (gestion des valeurs manquantes, encodage des variables catégorielles, normalisation des variables numériques)

-Diviser le jeu de données en ensembles d’entraînement et de test

-Entraîner des modèles de machine learning (comme la régression logistique)

-Effectuer des prédictions et calculer les probabilités associées

-Évaluer la performance du modèle à l’aide de mesures telles que la précision (accuracy), la matrice de confusion, le rapport de classification, et le score ROC-AUC

---

##🗂️ Structure du projet
 predire_le_churn_client/
      
       │── data.csv
       
       │── pipeline.py
       
       │── Notebook.ipynb
       
       │── test_pipeline.py
       
       │── README.md # Documentation du projet
      
       │── rapport.html
      
       │── .gitignore 
## 🚀 Installation et utilisation
1. Cloner le projet:
   
      `git clone https://github.com/Maryemelb/predire_le_churn_client.git`
   
   
      `cd predire_le_churn_client`
   
2. Créer un environnement virtuel:

   `python -m venv env`

4. Activer l’environnement

    `.\venv\Scripts\activate`
   
5. Installer les dépendances:
   
     `pip install pandas numpy scikit-learn jupyter seaborn pytest`
   
6. Lancer l’application:

     `python src/main.py`

7. Installer les dependecies
        
     pip install pandas numpy scikit-learn jupyter streamlit


##📊 Analyse exploratoire des données (EDA)
   **Colonnes catégorielles** : D’après le countplot, les variables gender et partner n’ont pas d’influence significative sur la variable cible Churn.
   Par conséquent, nous avons décidé de les supprimer afin de réduire la dimensionnalité du jeu de données et éviter d’introduire du bruit inutile dans le modèle.
  <img width="1280" height="720" alt="YouTube thumbnail ازرق عن التسويق الالكتروني" src="https://github.com/user-attachments/assets/b633b3ef-5e51-4ef0-b9b9-f682e25da80a" />
  **Colonnes numerique** : 
  Colonnes numériques : D’après la matrice de corrélation, toutes les variables numériques semblent avoir une influence sur la variable cible Churn.
  Certaines variables, comme tenure, MonthlyCharges et TotalCharges, montrent des corrélations plus marquées, ce qui indique qu’elles peuvent jouer un rôle important dans la prédiction du churn.
  Ces relations suggèrent qu’il est pertinent de conserver l’ensemble de ces variables pour l’entraînement du modèle afin d’améliorer sa performance.
  <img width="625" height="517" alt="output" src="https://github.com/user-attachments/assets/92a04bba-848b-4975-9aa8-dbac352e9f38" />

   **Évaluation du modèle**

| Modèle                    | Exactitude (Accuracy) |   Rappel (Recall)  |      F1-score      |
| :------------------------ | :-------------------: | :----------------: | :----------------: |
| **Régression Logistique** |   0.7111426543647977  | 0.7916666666666666 | 0.5990147783251232 |
| **SVC**                   |   0.6841731724627396  |      0.5859375     | 0.5027932960893855 |

  **Visualisations**

  
       **recall curve**
       
          Linear regresion:

<img width="567" height="455" alt="output" src="https://github.com/user-attachments/assets/02d7ec7f-7478-4e1c-8370-61661c4f4dd1" />

          SVC:
          
<img width="567" height="455" alt="output" src="https://github.com/user-attachments/assets/b711616b-7b7a-4a56-8643-ebe0e4795f27" />


  **Conclusion**
  
   Le score de la régression logistique est supérieur au F1-score du modèle SVC.
   Sur la base de ce résultat et de l’analyse des courbes, j’ai choisi d’appliquer la régression logistique.
  ## Data Normalization

La normalisation / standardisation est appliquée aux variables numériques pour s’assurer que toutes les caractéristiques sont sur la même échelle.

Cette étape améliore la convergence et la performance des algorithmes comme Logistic Regression et SVC, qui sont sensibles à l’échelle des variables.

Elle est mise en œuvre à l’aide de StandardScaler de sklearn ou d’autres méthodes similaires.

**Metrics After Normalization**

**Accurancy**: 0.7111426543647977

**recall**: 0.7916666666666666

**f1_score**: 0.5990147783251232

   ## Unit Tests (test_pipeline.py)

   Verify consistent dimensions between X and y after splitting.
   ## 👥 Auteurs
- Maryem Elbergui
   
