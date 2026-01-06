"""
统一异常检测框架示例
支持图像和表格两种模态的异常检测
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from torchvision import models
import torchvision.transforms as transforms
from PIL import Image


class ImageFeatureExtractor(nn.Module):
    """图像特征提取器：使用预训练ResNet提取特征"""
    
    def __init__(self, feature_dim=512):
        super(ImageFeatureExtractor, self).__init__()
        # 使用预训练的ResNet50作为backbone
        resnet = models.resnet50(pretrained=True)
        # 移除最后的分类层，保留特征提取部分
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        # 添加一个全连接层将特征映射到统一维度
        self.fc = nn.Linear(2048, feature_dim)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # x: (batch_size, 3, 224, 224)
        features = self.backbone(x)  # (batch_size, 2048, 1, 1)
        features = features.view(features.size(0), -1)  # (batch_size, 2048)
        features = self.fc(features)  # (batch_size, feature_dim)
        features = self.relu(features)
        return features


class TabularFeatureExtractor(nn.Module):
    """表格特征提取器：使用MLP将表格数据映射到统一特征空间"""
    
    def __init__(self, input_dim=6, feature_dim=512):
        super(TabularFeatureExtractor, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, feature_dim),
            nn.ReLU()
        )
    
    def forward(self, x):
        # x: (batch_size, input_dim)
        return self.mlp(x)


class UnifiedAnomalyDetector:
    """
    统一异常检测框架
    支持图像和表格两种模态
    """
    
    def __init__(self, feature_dim=512, device='cpu', mode='supervised'):
        """
        Args:
            feature_dim: 统一特征空间的维度
            device: 计算设备
            mode: 'supervised' 或 'unsupervised'
        """
        self.feature_dim = feature_dim
        self.device = device
        self.mode = mode
        
        # 初始化特征提取器
        self.image_extractor = ImageFeatureExtractor(feature_dim).to(device)
        self.tabular_extractor = TabularFeatureExtractor(
            input_dim=6, feature_dim=feature_dim
        ).to(device)
        
        # 图像预处理
        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # 异常检测器（根据模式选择）
        if mode == 'supervised':
            # 有监督：使用MLP分类器
            self.detector = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 2)  # 二分类：正常/异常
            ).to(device)
            self.criterion = nn.CrossEntropyLoss()
        else:
            # 无监督：使用One-Class SVM（在特征空间）
            self.detector = None  # 将在训练时初始化
            self.scaler = StandardScaler()
        
        # 特征标准化器（用于无监督方法）
        self.feature_scaler = StandardScaler()
    
    def extract_image_features(self, image_paths):
        """从图像路径提取特征"""
        self.image_extractor.eval()
        features_list = []
        
        with torch.no_grad():
            for img_path in image_paths:
                img = Image.open(img_path).convert('RGB')
                img_tensor = self.image_transform(img).unsqueeze(0).to(self.device)
                features = self.image_extractor(img_tensor)
                features_list.append(features.cpu().numpy())
        
        return np.vstack(features_list)
    
    def extract_tabular_features(self, tabular_data):
        """从表格数据提取特征"""
        self.tabular_extractor.eval()
        
        with torch.no_grad():
            if isinstance(tabular_data, np.ndarray):
                tabular_tensor = torch.FloatTensor(tabular_data).to(self.device)
            else:
                tabular_tensor = tabular_data.to(self.device)
            
            features = self.tabular_extractor(tabular_tensor)
            return features.cpu().numpy()
    
    def train_supervised(self, train_data, train_labels, modality, epochs=20, lr=1e-4):
        """
        有监督训练
        Args:
            train_data: 训练数据（图像路径列表或表格numpy数组）
            train_labels: 训练标签（0=正常，1=异常）
            modality: 'image' 或 'tabular'
            epochs: 训练轮数
            lr: 学习率
        """
        # 提取特征
        if modality == 'image':
            features = self.extract_image_features(train_data)
        else:
            features = self.extract_tabular_features(train_data)
        
        # 转换为tensor
        features_tensor = torch.FloatTensor(features).to(self.device)
        labels_tensor = torch.LongTensor(train_labels).to(self.device)
        
        # 训练分类器
        optimizer = torch.optim.Adam(self.detector.parameters(), lr=lr)
        self.detector.train()
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.detector(features_tensor)
            loss = self.criterion(outputs, labels_tensor)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 5 == 0:
                _, preds = torch.max(outputs, 1)
                acc = accuracy_score(labels_tensor.cpu().numpy(), preds.cpu().numpy())
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}, Acc: {acc:.4f}")
    
    def train_unsupervised(self, train_data, modality):
        """
        无监督训练（仅使用正常样本）
        Args:
            train_data: 训练数据（仅正常样本）
            modality: 'image' 或 'tabular'
        """
        # 提取特征
        if modality == 'image':
            features = self.extract_image_features(train_data)
        else:
            features = self.extract_tabular_features(train_data)
        
        # 标准化特征
        features_scaled = self.feature_scaler.fit_transform(features)
        
        # 训练One-Class SVM
        self.detector = OneClassSVM(kernel='rbf', nu=0.03, gamma='scale')
        self.detector.fit(features_scaled)
        print("无监督模型训练完成")
    
    def predict(self, test_data, modality):
        """
        预测异常
        Args:
            test_data: 测试数据
            modality: 'image' 或 'tabular'
        Returns:
            predictions: 预测结果（0=正常，1=异常）
            scores: 异常分数（可选）
        """
        # 提取特征
        if modality == 'image':
            features = self.extract_image_features(test_data)
        else:
            features = self.extract_tabular_features(test_data)
        
        if self.mode == 'supervised':
            # 有监督：使用分类器
            self.detector.eval()
            with torch.no_grad():
                features_tensor = torch.FloatTensor(features).to(self.device)
                outputs = self.detector(features_tensor)
                _, predictions = torch.max(outputs, 1)
                scores = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()  # 异常类概率
                return predictions.cpu().numpy(), scores
        else:
            # 无监督：使用One-Class SVM
            features_scaled = self.feature_scaler.transform(features)
            predictions_raw = self.detector.predict(features_scaled)  # +1正常，-1异常
            predictions = np.where(predictions_raw == 1, 0, 1)  # 转换为0/1
            scores = -self.detector.decision_function(features_scaled)  # 异常分数
            return predictions, scores


# ==================== 使用示例 ====================

def example_usage():
    """使用示例"""
    
    # 初始化统一检测器（有监督模式）
    detector_supervised = UnifiedAnomalyDetector(
        feature_dim=512,
        device='cpu',
        mode='supervised'
    )
    
    # 示例1：训练图像异常检测（有监督）
    # 假设有图像路径列表和标签
    # image_paths_train = ['path/to/image1.png', ...]
    # labels_train = [0, 1, 0, ...]  # 0=正常，1=异常
    # detector_supervised.train_supervised(
    #     image_paths_train, labels_train, 
    #     modality='image', epochs=20
    # )
    
    # 示例2：训练表格异常检测（有监督）
    # tabular_data_train = np.random.randn(100, 6)  # 100个样本，6维特征
    # labels_train = np.random.randint(0, 2, 100)
    # detector_supervised.train_supervised(
    #     tabular_data_train, labels_train,
    #     modality='tabular', epochs=20
    # )
    
    # 示例3：无监督模式
    detector_unsupervised = UnifiedAnomalyDetector(
        feature_dim=512,
        device='cpu',
        mode='unsupervised'
    )
    
    # 仅使用正常样本训练
    # normal_image_paths = ['path/to/normal1.png', ...]
    # detector_unsupervised.train_unsupervised(
    #     normal_image_paths, modality='image'
    # )
    
    # 预测
    # test_image_paths = ['path/to/test1.png', ...]
    # predictions, scores = detector_unsupervised.predict(
    #     test_image_paths, modality='image'
    # )
    
    print("统一异常检测框架示例代码已准备就绪")
    print("请根据实际数据调用相应的方法")


if __name__ == "__main__":
    example_usage()

