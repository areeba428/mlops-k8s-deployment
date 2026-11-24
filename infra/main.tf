resource "kubernetes_namespace" "mlops" {
  metadata {
    name = var.namespace
  }
}

resource "kubernetes_persistent_volume_claim" "mlflow_storage" {
  metadata {
    name      = "mlflow-pvc"
    namespace = kubernetes_namespace.mlops.metadata[0].name
  }
  spec {
    access_modes = ["ReadWriteOnce"]
    resources {
      requests = {
        storage = "2Gi"
      }
    }
  }
}
