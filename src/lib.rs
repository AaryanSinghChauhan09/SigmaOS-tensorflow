#![forbid(unsafe_code)]
//! SigmaOS TensorFlow integration: model graph and training lifecycle management.
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TensorflowError {
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("invalid layer: {0}")]
    InvalidLayer(String),
    #[error("not compiled: {0}")]
    NotCompiled(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum LayerType {
    Dense,
    Conv2D,
    LSTM,
    Dropout,
    BatchNorm,
    Flatten,
    MaxPooling2D,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TfLayer {
    pub name: String,
    pub layer_type: LayerType,
    pub units: Option<u32>,
}
impl TfLayer {
    pub fn new(
        name: &str,
        layer_type: LayerType,
        units: Option<u32>,
    ) -> Result<Self, TensorflowError> {
        if name.is_empty() {
            return Err(TensorflowError::InvalidLayer(
                "layer name cannot be empty".into(),
            ));
        }
        Ok(Self {
            name: name.into(),
            layer_type,
            units,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum TfModelState {
    Defined,
    Compiled,
    Trained,
    Exported,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TfModel {
    pub name: String,
    pub layers: Vec<TfLayer>,
    pub state: TfModelState,
    pub optimizer: String,
    pub loss: String,
    pub epochs_trained: u32,
}
impl TfModel {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            layers: vec![],
            state: TfModelState::Defined,
            optimizer: String::new(),
            loss: String::new(),
            epochs_trained: 0,
        }
    }
    pub fn add_layer(&mut self, l: TfLayer) {
        self.layers.push(l);
    }
    pub fn compile(&mut self, optimizer: &str, loss: &str) {
        self.optimizer = optimizer.into();
        self.loss = loss.into();
        self.state = TfModelState::Compiled;
    }
    pub fn train(&mut self, epochs: u32) -> Result<(), TensorflowError> {
        if self.state == TfModelState::Defined {
            return Err(TensorflowError::NotCompiled(self.name.clone()));
        }
        self.epochs_trained += epochs;
        self.state = TfModelState::Trained;
        Ok(())
    }
}

pub struct TfRegistry {
    models: Vec<TfModel>,
}
impl TfRegistry {
    pub fn new() -> Self {
        Self { models: vec![] }
    }
    pub fn register(&mut self, m: TfModel) {
        self.models.push(m);
    }
    pub fn get_model(&self, name: &str) -> Result<&TfModel, TensorflowError> {
        self.models
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| TensorflowError::ModelNotFound(name.into()))
    }
    pub fn trained_models(&self) -> Vec<&TfModel> {
        self.models
            .iter()
            .filter(|m| m.state == TfModelState::Trained || m.state == TfModelState::Exported)
            .collect()
    }
}
impl Default for TfRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_model_training_lifecycle_aaa() {
        // Arrange
        let mut reg = TfRegistry::new();
        let mut m = TfModel::new("image_classifier");
        m.add_layer(TfLayer::new("conv1", LayerType::Conv2D, Some(32)).unwrap());
        m.add_layer(TfLayer::new("flat", LayerType::Flatten, None).unwrap());
        m.add_layer(TfLayer::new("output", LayerType::Dense, Some(10)).unwrap());
        // Act
        m.compile("adam", "sparse_categorical_crossentropy");
        m.train(50).unwrap();
        reg.register(m);
        // Assert
        assert_eq!(reg.trained_models().len(), 1);
        assert_eq!(
            reg.get_model("image_classifier").unwrap().epochs_trained,
            50
        );
    }
    #[test]
    fn test_train_before_compile_aaa() {
        // Arrange
        let mut m = TfModel::new("uncompiled");
        // Act
        let result = m.train(10);
        // Assert
        assert!(matches!(result, Err(TensorflowError::NotCompiled(_))));
    }
    #[test]
    fn test_invalid_layer_name_aaa() {
        // Arrange / Act
        let result = TfLayer::new("", LayerType::Dense, Some(128));
        // Assert
        assert!(matches!(result, Err(TensorflowError::InvalidLayer(_))));
    }
    #[test]
    fn test_model_not_found_aaa() {
        // Arrange
        let reg = TfRegistry::new();
        // Act / Assert
        assert!(matches!(
            reg.get_model("missing"),
            Err(TensorflowError::ModelNotFound(_))
        ));
    }

    #[test]
    fn test_compile_sets_state_and_hyperparams_aaa() {
        // Arrange
        let mut m = TfModel::new("net");
        // Act
        m.compile("sgd", "mse");
        // Assert
        assert_eq!(m.state, TfModelState::Compiled);
        assert_eq!(m.optimizer, "sgd");
        assert_eq!(m.loss, "mse");
    }

    #[test]
    fn test_train_accumulates_epochs_aaa() {
        // Arrange
        let mut m = TfModel::new("net");
        m.compile("adam", "crossentropy");
        // Act
        m.train(10).unwrap();
        m.train(5).unwrap();
        // Assert
        assert_eq!(m.epochs_trained, 15);
        assert_eq!(m.state, TfModelState::Trained);
    }

    #[test]
    fn test_layer_units_optional_preserved_aaa() {
        // Arrange / Act
        let l = TfLayer::new("dense1", LayerType::Dense, Some(256)).unwrap();
        let l2 = TfLayer::new("drop", LayerType::Dropout, None).unwrap();
        // Assert
        assert_eq!(l.units, Some(256));
        assert_eq!(l2.units, None);
    }

    #[test]
    fn test_untrained_model_not_in_trained_list_aaa() {
        // Arrange
        let mut reg = TfRegistry::new();
        reg.register(TfModel::new("raw"));
        // Act / Assert
        assert!(reg.trained_models().is_empty());
    }
}
