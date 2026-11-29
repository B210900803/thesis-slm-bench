# Kubernetes демо (Mac, Docker Desktop)

```
хэрэглэгч ─▶ Service/router ─▶ router pod (03_router, hybrid) ─┬▶ slm-qwen3  (general) qwen3:1.7b
                                                               ├▶ slm-coder  (code)    qwen2.5-coder:1.5b
                                                               ├▶ slm-math   (math)    deepseek-r1:1.5b
                                                               ├▶ slm-gemma  (docs)    gemma3:1b
                                                               ├▶ slm-tools  (tools)   llama3.2:1b
                                                               ├▶ slm-struct (struct)  qwen2.5:1.5b
                                                               └▶ slm-write  (write)   smollm2:1.7b
```
Эрчим хүчний хэмжилт Colab L4 дээр (05/08) хийгдсэн. Энэ нь архитектурыг Kubernetes дээр ажиллуулж буй демо.
7 ангилал тус бүр өөрийн SLM-тэй. CPU-д тохируулж жижиг Ollama загварууд ашигласан (ConfigMap `router-config`-оос солино).

## 1. Бэлтгэл (нэг удаа)
1. Docker Desktop суулга → Settings → **Resources**: Memory ≥ 10 GB, Disk ≥ 40 GB
2. Settings → **Kubernetes** → Enable Kubernetes → Apply & Restart
3. `kubectl get nodes` → `docker-desktop   Ready`

## 2. Router image build (repo-ийн үндсэн хавтаснаас, ~5-10 мин)
```
docker build -f k8s/Dockerfile -t slm-router:1.2 .
```
Хөнгөн хувилбар: `--build-arg BACKEND=tfidf`

## 3. Байршуулах
```
kubectl apply -f k8s/slm-k8s.yaml
kubectl -n slm get pods -w        # бүгд READY 1/1 болтол (загвар татахад 5-15 мин)
```

## 4. Демо
```
kubectl -n slm port-forward svc/router 8080:80      # өөр терминалд нээлттэй үлдээ
python 11_k8s_demo.py
curl -s localhost:8080/v1/ask -H 'Content-Type: application/json' -d '{"query":"2x + 5 = 17 тэгшитгэлийг бод"}'
curl -s localhost:8080/metrics
```

## Вэб интерфэйс
Router өөрөө хуудсаа үзүүлнэ, нэмэлт сервер хэрэггүй:
```
python 12_ui_results.py                              # туршилтын бодит тоог ui/results.json болгоно (build-ээс өмнө)
docker build -f k8s/Dockerfile -t slm-router:1.2 .
kubectl apply -f k8s/slm-k8s.yaml
kubectl -n slm rollout restart deploy/router         # ижил tag-тай image-ийг дахин ачаалуулах
kubectl -n slm port-forward svc/router 8080:80
open http://localhost:8080
```
- **Туршиж үзэх**: асуулт бичихэд router аль SLM-ийг сонгосныг утас гэрэлтэж харуулна. Унтарсан SLM (0 pod) анивчиж асна (cold start), хариулж буй нь шарлаж гэрэлтэнэ.
- **Туршилтын үр дүн**: эрчим хүч, хугацаа, чанар, зардал, router-уудын харьцуулалт.
- Router-т холбогдохгүй бол (жишээ нь `ui/index.html`-ийг шууд нээвэл) **жишээ горим**оор ажиллаж, үүнийгээ дээд талд нь бичнэ.

## 5. Хамгаалалтад үзүүлэх Kubernetes онцлогууд
```
kubectl -n slm get deploy,svc,pods -o wide                  # архитектур
kubectl -n slm scale deploy slm-gemma --replicas=0          # ашиглагдахгүй SLM-ийг унтраах (эрчим хүч хэмнэх санаа)
kubectl -n slm scale deploy router --replicas=2             # router-ийг хэвтээ тэлэх
kubectl -n slm top pods                                     # (metrics-server суулгасан бол) CPU/RAM
kubectl -n slm logs deploy/router
```

## Scale-to-zero (ашиглагдаагүй SLM-ийг бүрэн унтраах)
Router нь Kubernetes API-аар SLM deployment-уудын тоог өөрөө удирдана (Knative/KEDA-ийн "activator" зарчим):
- Асуулт ирэхэд тухайн SLM 0 pod-той бол → 1 болгож асаагаад, бэлэн болтол хүлээнэ (**cold start**).
- `IDLE_SECONDS` (120 с) ашиглагдаагүй SLM → 0 болгож унтраана (санах ой, CPU, сул зогсолтын цахилгаан 0).
- Эрх: `slm-router` ServiceAccount + `slm-scaler` Role (зөвхөн `slm` namespace-ийн deployment).
- Тохиргоо: ConfigMap `router-config` → `SCALE_TO_ZERO`, `IDLE_SECONDS`.
```
kubectl -n slm get deploy -w                 # READY 0/0 -> 1/1 -> 0/0 өөрчлөлтийг харна
curl -s localhost:8080/scale                 # deployment бүрийн replicas, сул зогссон хугацаа
curl -s localhost:8080/metrics | grep -E "cold|scale"
```

## Алдаа засах
| Шинж | Шийдэл |
|---|---|
| router `ErrImagePull` / `ImagePullBackOff` | Image Docker Desktop-ийн кластерт харагдахгүй байна. Docker Desktop-ийн Kubernetes-ийг **kubeadm** горимоор асаа, эсвэл `docker tag slm-router:1.0 <dockerhub-нэр>/slm-router:1.0 && docker push ...` хийж YAML-ийн `image`-ийг соль |
| `/v1/ask` 503 "Connection refused" ачаалалтай үед | Readiness probe хугацаа хэтэрсэн; энэ YAML-д timeoutSeconds 20 болгосон |
| SLM pod `OOMKilled` | Docker Desktop-ийн Memory-г нэм, эсвэл `kubectl -n slm scale deploy slm-math --replicas=0` |
| `/v1/ask` 503 | Тухайн SLM pod READY биш (`kubectl -n slm get pods`) |
| Устгах | `kubectl delete ns slm` |
