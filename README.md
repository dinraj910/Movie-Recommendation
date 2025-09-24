# 🎬 Movie Recommendation System using Cosine Similarity

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0+-green.svg)](https://pandas.pydata.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-red.svg)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📋 Table of Contents
- [🎯 Project Overview](#-project-overview)
- [🔍 What is Cosine Similarity?](#-what-is-cosine-similarity)
- [📊 Dataset Information](#-dataset-information)
- [🛠️ Technologies Used](#️-technologies-used)
- [⚙️ Installation & Setup](#️-installation--setup)
- [🚀 How It Works](#-how-it-works)
- [📈 Results & Output](#-results--output)
- [🌍 Real-World Applications](#-real-world-applications)
- [🔮 Future Enhancements](#-future-enhancements)
- [👨‍💻 Contributing](#-contributing)
- [📄 License](#-license)

## 🎯 Project Overview

This project implements a **collaborative filtering-based movie recommendation system** using **cosine similarity** to find similar users and recommend movies. The system analyzes user rating patterns to identify users with similar preferences and suggests movies that similar users have enjoyed.

### 🎪 Key Features:
- 🔍 **User-based Collaborative Filtering**: Finds users with similar movie preferences
- 📊 **Cosine Similarity Calculation**: Measures similarity between users based on their ratings
- 🎬 **Personalized Recommendations**: Provides top-N movie recommendations for any user
- 📈 **Scalable Architecture**: Handles large datasets efficiently
- 🎨 **Interactive Jupyter Notebook**: Easy to understand and modify

## 🔍 What is Cosine Similarity?

**Cosine Similarity** is a metric used to measure how similar two entities are, regardless of their size. In our movie recommendation system, it helps us find users with similar taste in movies.

### 🧮 Mathematical Foundation:

The cosine similarity between two vectors **A** and **B** is calculated as:

```
Cosine Similarity = (A · B) / (||A|| × ||B||)
```

Where:
- `A · B` is the dot product of vectors A and B
- `||A||` and `||B||` are the magnitudes of vectors A and B

### 📊 In Our Context:
- **Vectors**: Each user's rating history (e.g., [5, 0, 4, 0, 3, 2, ...])
- **Range**: Similarity scores range from -1 to 1
  - **1**: Perfect similarity (identical preferences)
  - **0**: No correlation
  - **-1**: Perfect dissimilarity (opposite preferences)

### 🎯 Why Cosine Similarity?
- ✅ **Scale-independent**: Focuses on rating patterns, not absolute values
- ✅ **Efficient**: Fast computation for large datasets
- ✅ **Robust**: Handles sparse data well (many unrated movies)
- ✅ **Interpretable**: Easy to understand similarity scores

## 📊 Dataset Information

### 🎬 MovieLens 100K Dataset
We use the famous **MovieLens 100K** dataset provided by GroupLens Research.

#### 📈 Dataset Statistics:
- **👥 Users**: 943 unique users
- **🎭 Movies**: 1,664 unique movies
- **⭐ Ratings**: 100,000 ratings
- **📅 Time Period**: September 19, 1997 to April 22, 1998
- **🎯 Rating Scale**: 1-5 stars (integer values)
- **📊 User-Item Matrix**: 943 × 1,664 dimensions

#### 📁 Data Structure:
```
Ratings Data (u.data):
- user_id: Unique user identifier (1-943)
- movie_id: Unique movie identifier (1-1682)
- rating: Rating given by user (1-5)
- timestamp: Unix timestamp of rating

Movies Data (u.item):
- movie_id: Unique movie identifier
- title: Movie title with release year
- Additional metadata (genres, release info)
```

#### 🔍 Data Quality:
- **✅ Complete**: No missing user or movie IDs
- **✅ Consistent**: All ratings within valid range
- **✅ Diverse**: Wide variety of genres and preferences
- **✅ Sparse**: ~93.7% sparsity (realistic for recommendation systems)

## 🛠️ Technologies Used

| Technology | Purpose | Version |
|------------|---------|---------|
| ![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) | Core Programming Language | 3.11+ |
| ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white) | Data Manipulation & Analysis | 2.0+ |
| ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white) | Numerical Computing | 1.24+ |
| ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white) | Machine Learning Library | 1.3+ |
| ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white) | Interactive Development | Latest |

## ⚙️ Installation & Setup

### 🔧 Prerequisites
- Python 3.11 or higher
- pip package manager

### 📦 Installation Steps

1. **Clone the Repository**
   ```bash
   git clone https://github.com/your-username/movie-recommendation-system.git
   cd movie-recommendation-system
   ```

2. **Install Required Packages**
   ```bash
   pip install pandas numpy scikit-learn jupyter matplotlib seaborn
   ```

3. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook Movie_Recommendation.ipynb
   ```

4. **Run the Analysis**
   - Execute all cells sequentially
   - The dataset will be automatically downloaded from the web

## 🚀 How It Works

### 🔄 System Workflow

```mermaid
graph TD
    A[📊 Load MovieLens Data] --> B[🔗 Merge Ratings & Movies]
    B --> C[📋 Create User-Item Matrix]
    C --> D[🔢 Fill Missing Values with 0]
    D --> E[📐 Calculate Cosine Similarity]
    E --> F[🎯 Find Similar Users]
    F --> G[⭐ Generate Recommendations]
    G --> H[📈 Return Top-N Movies]
```

### 📋 Step-by-Step Process:

#### 1️⃣ **Data Loading & Preparation**
```python
# Load ratings and movie data
ratings = pd.read_csv(url, sep="\t", names=["user_id", "movie_id", "rating", "timestamp"])
movies = pd.read_csv(movies_url, sep="|", names=["movie_id","title"], usecols=[0,1])
df = ratings.merge(movies, on="movie_id")
```

#### 2️⃣ **User-Item Matrix Creation**
```python
# Create pivot table: users × movies
user_movie_matrix = df.pivot_table(index="user_id", columns="title", values="rating")
# Matrix shape: (943 users, 1664 movies)
```

#### 3️⃣ **Cosine Similarity Calculation**
```python
# Fill NaN values with 0 and calculate similarity
matrix_filled = user_movie_matrix.fillna(0)
user_similarity = cosine_similarity(matrix_filled)
```

#### 4️⃣ **Recommendation Generation**
```python
def recommend_movies(user_id, k=5, n_recommendations=10):
    # 1. Find top-k similar users
    # 2. Get movies rated by similar users
    # 3. Calculate weighted average ratings
    # 4. Return top-N unrated movies
```

## 📈 Results & Output

### 🎯 Sample Recommendations for User #1:

| Rank | Movie Title | Predicted Rating | 🎭 Genre |
|------|-------------|------------------|----------|
| 1 | Little Buddha (1993) | 5.0 | Drama |
| 2 | Alien: Resurrection (1997) | 5.0 | Sci-Fi |
| 3 | Titanic (1997) | 5.0 | Romance/Drama |
| 4 | L.A. Confidential (1997) | 5.0 | Crime/Drama |
| 5 | Emma (1996) | 5.0 | Romance/Comedy |

### 📊 Similar Users Analysis:
```
Top 5 Similar Users to User #1:
- User 916: 56.63% similarity
- User 864: 54.93% similarity  
- User 457: 54.14% similarity
- User 92:  53.94% similarity
- User 268: 53.89% similarity
```

### 🎪 Performance Metrics:
- **⚡ Computation Time**: ~12 seconds for similarity matrix
- **🎯 Recommendation Speed**: <0.2 seconds per user
- **📊 Coverage**: Recommends from 1,664 available movies
- **🔍 Precision**: High-quality recommendations based on user similarity

## 🌍 Real-World Applications

### 🎬 **Entertainment Industry**
- **Netflix, Amazon Prime, Disney+**: Movie and TV show recommendations
- **Spotify, Apple Music**: Music recommendation systems
- **YouTube, TikTok**: Video content suggestions
- **Gaming Platforms**: Game recommendations based on play history

### 🛍️ **E-Commerce**
- **Amazon**: "Customers who bought this also bought..."
- **eBay**: Product recommendations
- **Alibaba**: Cross-selling and upselling

### 📱 **Social Media & Content**
- **Facebook, Instagram**: Content feed optimization
- **Twitter**: Tweet recommendations
- **LinkedIn**: Job and connection suggestions
- **Medium**: Article recommendations

### 🏪 **Retail & Marketing**
- **Target, Walmart**: Product placement and bundling
- **Fashion Industry**: Style and outfit recommendations
- **Food Delivery**: Restaurant and dish suggestions

### 📚 **Education & Learning**
- **Coursera, edX**: Course recommendations
- **Khan Academy**: Learning path suggestions
- **Research Platforms**: Paper and literature recommendations

### 💰 **Financial Services**
- **Investment Platforms**: Stock and fund recommendations
- **Insurance**: Policy suggestions
- **Banking**: Financial product recommendations

## 🔮 Future Enhancements

### 🎯 **Algorithm Improvements**
- [ ] **Matrix Factorization**: Implement SVD, NMF for better accuracy
- [ ] **Deep Learning**: Neural collaborative filtering
- [ ] **Hybrid Systems**: Combine collaborative + content-based filtering
- [ ] **Temporal Analysis**: Consider rating timestamp patterns

### 📊 **Feature Additions**
- [ ] **Cold Start Problem**: Handle new users/movies
- [ ] **Demographic Filtering**: Age, gender-based recommendations
- [ ] **Genre-Based**: Content-based filtering integration
- [ ] **Real-time Updates**: Dynamic similarity computation

### 🔧 **Technical Enhancements**
- [ ] **API Development**: REST API for recommendations
- [ ] **Web Interface**: React/Flask-based UI
- [ ] **Database Integration**: PostgreSQL/MongoDB storage
- [ ] **Scalability**: Apache Spark for large datasets

### 📈 **Evaluation Metrics**
- [ ] **RMSE/MAE**: Rating prediction accuracy
- [ ] **Precision@K/Recall@K**: Top-K recommendation quality
- [ ] **Diversity Metrics**: Recommendation variety
- [ ] **A/B Testing**: User satisfaction measurement

## 🏗️ Project Structure

```
Movie-Recommendation-System/
│
├── 📓 Movie_Recommendation.ipynb    # Main Jupyter notebook
├── 🐍 movie_recommendation.py       # Python script version
├── 📖 README.md                     # This file
├── 📊 requirements.txt              # Dependencies
├── 📁 data/                         # Data directory (optional)
│   ├── sample_output.csv
│   └── similarity_matrix.pkl
├── 🖼️ images/                       # Screenshots and diagrams
│   ├── workflow_diagram.png
│   ├── results_screenshot.png
│   └── similarity_heatmap.png
└── 📄 LICENSE                       # MIT License
```

## 🎓 Learning Outcomes

By studying this project, you will understand:

### 🧠 **Machine Learning Concepts**
- ✅ Collaborative Filtering techniques
- ✅ Similarity metrics and their applications
- ✅ Unsupervised learning in recommendation systems
- ✅ Matrix operations and sparse data handling

### 📊 **Data Science Skills**
- ✅ Data preprocessing and cleaning
- ✅ Exploratory data analysis (EDA)
- ✅ Feature engineering for recommendations
- ✅ Performance evaluation methods

### 💻 **Programming Techniques**
- ✅ Pandas for data manipulation
- ✅ NumPy for numerical computations
- ✅ Scikit-learn for ML algorithms
- ✅ Efficient code optimization

## 👨‍💻 Contributing

Contributions are welcome! Here's how you can help:

1. **🍴 Fork the repository**
2. **🌿 Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **💻 Commit your changes** (`git commit -m 'Add amazing feature'`)
4. **🚀 Push to the branch** (`git push origin feature/amazing-feature`)
5. **🔄 Open a Pull Request**

### 🎯 Areas for Contribution:
- 🐛 Bug fixes and optimizations
- 📖 Documentation improvements
- ✨ New features and algorithms
- 🧪 Test cases and validation
- 🎨 UI/UX improvements

## 📞 Contact & Support

- **👤 Author**: DINRAJ K DINESH
- **📧 Email**: dinrajdinesh564@gmail.com

---

## 🏆 Acknowledgments

- **🎬 MovieLens Dataset**: GroupLens Research at University of Minnesota
- **📚 Scikit-learn**: For excellent machine learning tools
- **🐼 Pandas Community**: For powerful data manipulation capabilities
- **🔬 Research Papers**: Various collaborative filtering research

---

## 📊 Project Stats

![Languages](https://img.shields.io/github/languages/top/your-username/movie-recommendation-system)
![Code Size](https://img.shields.io/github/languages/code-size/your-username/movie-recommendation-system)
![Last Commit](https://img.shields.io/github/last-commit/your-username/movie-recommendation-system)
![Issues](https://img.shields.io/github/issues/your-username/movie-recommendation-system)
![Stars](https://img.shields.io/github/stars/your-username/movie-recommendation-system)

---

<div align="center">

### 🌟 If you found this project helpful, please give it a star! ⭐

**Built with ❤️ and lots of ☕**

</div>

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2024 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
