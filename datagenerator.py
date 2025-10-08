import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, coo_matrix
from sklearn.model_selection import train_test_split


class DataGenerator:
    def __init__(self, n_users=1000, n_items=500, random_state=42):
        self.n_users = n_users
        self.n_items = n_items
        self.random_state = random_state
        np.random.seed(random_state)
    
    def generate_implicit_data(self, sparsity=0.95, alpha=40):
        """
        Генерация данных для неявной обратной связи
        """
        print("Генерация неявных данных...")
        
        # Создаем базовые паттерны (латентные факторы)
        n_factors = 10
        user_factors = np.random.normal(0, 1, (self.n_users, n_factors))
        item_factors = np.random.normal(0, 1, (self.n_items, n_factors))
        
        # Генерируем "истинные" взаимодействия
        true_scores = user_factors @ item_factors.T
        true_probs = 1 / (1 + np.exp(-true_scores))  # сигмоида для вероятностей
        
        # Создаем разреженную матрицу взаимодействий
        interactions = np.zeros((self.n_users, self.n_items))
        
        for u in range(self.n_users):
            for i in range(self.n_items):
                if np.random.random() > sparsity:  # с вероятностью (1-sparsity) создаем взаимодействие
                    # Количество взаимодействий основано на вероятности
                    count = np.random.poisson(true_probs[u, i] * 10)
                    interactions[u, i] = count if count > 0 else 1
        
        ratings_sparse = csr_matrix(interactions)
        density = 1 - (ratings_sparse.nnz / (self.n_users * self.n_items))
        
        print(f"Сгенерировано: {self.n_users} пользователей, {self.n_items} товаров")
        print(f"Взаимодействий: {ratings_sparse.nnz}")
        print(f"Разреженность: {density:.2%}")
        
        return ratings_sparse, user_factors, item_factors
    
    def generate_explicit_data(self, sparsity=0.9, min_rating=1, max_rating=5):
        """
        Генерация данных для явных оценок (рейтингов)
        """
        print("Генерация явных данных...")
        
        # Создаем базовые паттерны
        n_factors = 8
        user_bias = np.random.normal(0, 1, self.n_users)
        item_bias = np.random.normal(0, 1, self.n_items)
        user_factors = np.random.normal(0, 1, (self.n_users, n_factors))
        item_factors = np.random.normal(0, 1, (self.n_items, n_factors))
        
        # Генерируем истинные рейтинги
        true_ratings = (user_factors @ item_factors.T + 
                       user_bias.reshape(-1, 1) + item_bias.reshape(1, -1))
        
        # Масштабируем до диапазона оценок
        true_min, true_max = true_ratings.min(), true_ratings.max()
        true_ratings = (true_ratings - true_min) / (true_max - true_min)
        true_ratings = true_ratings * (max_rating - min_rating) + min_rating
        
        # Создаем разреженную матрицу оценок
        ratings = np.zeros((self.n_users, self.n_items))
        
        for u in range(self.n_users):
            # Каждый пользователь оценивает случайное количество товаров
            n_ratings = np.random.randint(5, 50)
            rated_items = np.random.choice(self.n_items, n_ratings, replace=False)
            
            for i in rated_items:
                # Добавляем шум к истинному рейтингу
                noise = np.random.normal(0, 0.5)
                rating = np.clip(true_ratings[u, i] + noise, min_rating, max_rating)
                ratings[u, i] = round(rating)
        
        ratings_sparse = csr_matrix(ratings)
        
        print(f"Сгенерировано: {self.n_users} пользователей, {self.n_items} товаров")
        print(f"Оценок: {ratings_sparse.nnz}")
        print(f"Разреженность: {1 - (ratings_sparse.nnz / (self.n_users * self.n_items)):.2%}")
        
        return ratings_sparse, user_factors, item_factors

    def split_data_stratified(self, ratings, test_size=0.2, by_user=True):
        """
        Стратифицированное разделение по пользователям
        """
        if by_user:
            return self._split_by_users(ratings, test_size)
        else:
            return self._split_global(ratings, test_size)
    
    def _split_by_users(self, ratings, test_size):
        """
        Разделение: для каждого пользователя отделяем часть взаимодействий
        """
        train_data = ratings.copy().tolil()
        test_data = csr_matrix(ratings.shape)
        
        for u in range(self.n_users):
            user_ratings = ratings[u].nonzero()[1]
            if len(user_ratings) > 1:
                n_test = max(1, int(len(user_ratings) * test_size))
                test_indices = np.random.choice(
                    user_ratings, 
                    size=n_test, 
                    replace=False
                )
                
                # Переносим выбранные оценки в тестовую выборку
                for i in test_indices:
                    test_data[u, i] = train_data[u, i]
                    train_data[u, i] = 0
        
        return csr_matrix(train_data), csr_matrix(test_data)
    
    def _split_global(self, ratings, test_size):
        """
        Глобальное случайное разделение всех взаимодействий
        """
        # Преобразуем в COO формат для удобства
        coo_ratings = ratings.tocoo()
        indices = list(zip(coo_ratings.row, coo_ratings.col, coo_ratings.data))
        
        # Разделяем индексы
        train_indices, test_indices = train_test_split(
            indices, test_size=test_size, random_state=self.random_state
        )
        
        # Создаем train матрицу
        train_rows, train_cols, train_data = zip(*train_indices) if train_indices else ([], [], [])
        train_matrix = coo_matrix(
            (train_data, (train_rows, train_cols)), 
            shape=ratings.shape
        ).tocsr()
        
        # Создаем test матрицу
        test_rows, test_cols, test_data = zip(*test_indices) if test_indices else ([], [], [])
        test_matrix = coo_matrix(
            (test_data, (test_rows, test_cols)), 
            shape=ratings.shape
        ).tocsr()
        
        return train_matrix, test_matrix

    def save_data(self, ratings, filename):
        """
        Сохранение данных в файл
        """
        coo_ratings = ratings.tocoo()
        df = pd.DataFrame({
            'user_id': coo_ratings.row,
            'item_id': coo_ratings.col,
            'rating': coo_ratings.data
        })
        df.to_csv(filename, index=False)
        print(f"Данные сохранены в {filename}")

    def load_data(self, filename, shape=None):
        """
        Загрузка данных из файла
        """
        df = pd.read_csv(filename)
        if shape is None:
            shape = (df['user_id'].max() + 1, df['item_id'].max() + 1)
        
        ratings = coo_matrix(
            (df['rating'], (df['user_id'], df['item_id'])),
            shape=shape
        ).tocsr()
        
        print(f"Данные загружены из {filename}")
        return ratings