import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    order = np.argsort(feature_vector)
    x = np.asarray(feature_vector, dtype=float)[order]
    y = np.asarray(target_vector)[order]

    positions = np.where(x[:-1] != x[1:])[0]
    if len(positions) == 0:
        return np.array([]), np.array([]), None, None

    thresholds = (x[positions] + x[positions + 1]) / 2
    left_size = positions + 1
    right_size = len(y) - left_size

    left_ones = np.cumsum(y == 1)[positions]
    right_ones = np.sum(y == 1) - left_ones
    p_left = left_ones / left_size
    p_right = right_ones / right_size

    h_left = 2 * p_left * (1 - p_left)
    h_right = 2 * p_right * (1 - p_right)
    ginis = -(left_size * h_left + right_size * h_right) / len(y)

    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types=None, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if feature_types is not None and any(t not in ('real', 'categorical') for t in feature_types):
            raise ValueError('There is unknown feature type')

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if (np.all(sub_y == sub_y[0])
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(sub_y) < self._min_samples_split
                or len(sub_y) < 2 * self._min_samples_leaf):
            node['type'] = 'terminal'
            node['class'] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == 'real':
                feature_vector = sub_X[:, feature].astype(float)
            elif feature_type == 'categorical':
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {key: clicks[key] / counts[key] for key in counts}
                sorted_categories = sorted(ratio, key=ratio.get)
                categories_map = {key: i for i, key in enumerate(sorted_categories)}
                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if len(thresholds) == 0:
                continue

            left_sizes = np.searchsorted(np.sort(feature_vector), thresholds)
            valid = (left_sizes >= self._min_samples_leaf) & (len(sub_y) - left_sizes >= self._min_samples_leaf)
            if not valid.any():
                continue

            thresholds, ginis = thresholds[valid], ginis[valid]
            best = np.argmax(ginis)
            threshold, gini = thresholds[best], ginis[best]
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == 'real':
                    threshold_best = threshold
                else:
                    threshold_best = [key for key, value in categories_map.items() if value < threshold]

        if feature_best is None:
            node['type'] = 'terminal'
            node['class'] = Counter(sub_y).most_common(1)[0][0]
            return

        node['type'] = 'nonterminal'
        node['feature_split'] = feature_best
        if self._feature_types[feature_best] == 'real':
            node['threshold'] = threshold_best
        else:
            node['categories_split'] = threshold_best

        node['left_child'], node['right_child'] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node['left_child'], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node['right_child'], depth + 1)

    def _predict_node(self, x, node):
        if node['type'] == 'terminal':
            return node['class']

        feature = node['feature_split']
        if self._feature_types[feature] == 'real':
            is_left = float(x[feature]) < node['threshold']
        else:
            is_left = x[feature] in node['categories_split']

        if is_left:
            return self._predict_node(x, node['left_child'])
        return self._predict_node(x, node['right_child'])

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_, y = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError('Only binary classification is supported')
        self.n_features_in_ = X.shape[1]
        self._feature_types = self.feature_types if self.feature_types is not None else ['real'] * X.shape[1]
        if len(self._feature_types) != X.shape[1]:
            raise ValueError('Incorrect number of feature types')

        self._min_samples_split = 2 if self.min_samples_split is None else self.min_samples_split
        self._min_samples_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf
        if isinstance(self._min_samples_split, (float, np.floating)):
            if not 0 < self._min_samples_split <= 1:
                raise ValueError('Incorrect min_samples_split')
            self._min_samples_split = max(2, int(np.ceil(self._min_samples_split * len(y))))
        if isinstance(self._min_samples_leaf, (float, np.floating)):
            if not 0 < self._min_samples_leaf <= 0.5:
                raise ValueError('Incorrect min_samples_leaf')
            self._min_samples_leaf = int(np.ceil(self._min_samples_leaf * len(y)))
        if self._min_samples_split < 2 or self._min_samples_leaf < 1:
            raise ValueError('Incorrect sample limits')
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError('Incorrect max_depth')

        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        predicted = []
        for x in np.asarray(X):
            predicted.append(self._predict_node(x, self._tree))
        return self.classes_[np.array(predicted, dtype=int)]

    def _depth(self, node):
        if node['type'] == 'terminal':
            return 0
        return 1 + max(self._depth(node['left_child']), self._depth(node['right_child']))

    def get_depth(self):
        return self._depth(self._tree)
