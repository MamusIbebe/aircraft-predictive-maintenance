# Step 18: Deploy the engine API to your home Kubernetes lab

**Goal:** run `mamus080/engine-api` on your VMware Kubernetes cluster as 2 self-healing pods behind one stable address, then send it a prediction from your laptop.

**What I already checked for you:** I pulled your image from Docker Hub and ran it with the exact same limits these manifests use (non-root user 1000, 1 CPU, 1 GiB memory, all Linux capabilities dropped). `/health` answered, engine 34 came back as **5.3 flights left, CRITICAL**, and the container used about **260 MB of RAM**. So the image is fine; anything that goes wrong below is cluster plumbing, not your code.

Facts about your image (read from Docker Hub):
| | |
|---|---|
| Image | `docker.io/mamus080/engine-api` (public, linux/amd64, ~420 MB compressed) |
| Tags | `latest` and `25fe0563afb8...` (the git commit your GitHub Actions run built; same image) |
| Port | 8000 (uvicorn) |
| Endpoints | `GET /health`, `GET /predict/fleet-engine/{1-100}`, `POST /predict`, `GET /docs` |
| Runs as | `appuser`, uid 1000 |

---

## The picture (say this in interviews)

```
your laptop ──http://<node-IP>:30080──► Service "engine-api" (NodePort)
                                             │  load-balances across pods with label app=engine-api
                                   ┌─────────┴─────────┐
                                   ▼                   ▼
                              Pod 1 (8000)        Pod 2 (8000)      ◄── created and kept alive by
                                                                        Deployment "engine-api" (replicas: 2)
```

- **Deployment**: "always keep 2 copies of this container running". Crash, node reboot, deleted pod: it starts a new one.
- **Pod**: one running copy of your container. Pods are disposable and get a new IP each time.
- **Service**: one stable name and port in front of the pods, so callers never need to know pod IPs.
- **NodePort**: opens port 30080 on *every* node's IP, which is the simplest way into a home lab that has no cloud load balancer.
- **Probes**: Kubernetes calls `/health`. *Startup* waits for PyTorch and the model to load. *Readiness* decides whether a pod gets traffic. *Liveness* restarts a pod that hangs.
- **Requests and limits**: the scheduler reserves 0.25 CPU and 512 MiB per pod, and the pod may burst to 1 CPU and 1 GiB. Above 1 GiB it is killed with `OOMKilled`.

## Files in this folder

| File | What it creates |
|---|---|
| `00-namespace.yaml` | namespace `engine-api` (a folder for everything in this project) |
| `01-deployment.yaml` | the Deployment: 2 pods, probes, resources, non-root security settings |
| `02-service.yaml` | the NodePort Service on port **30080** |
| `optional/service-loadbalancer.yaml` | only if you have MetalLB (kubeadm) or k3s's built-in load balancer |
| `samples/engine34.json` | engine 34's 203 flights from the NASA test set, for the `POST /predict` test |

Most lines of the YAML has a comment that says why it's there. Read `01-deployment.yaml` once before an interview.

---

## 0. Before you start (2 minutes)

Run these on whichever machine has `kubectl` working (usually your control-plane VM):

```
kubectl get nodes -o wide
```
You want every node `Ready`. Write down one node's **INTERNAL-IP** (e.g. `192.168.1.51`); that's the address you'll use from your laptop.

```
kubectl top nodes        # optional; needs metrics-server. Each worker should have ~1 GiB RAM free.
```

Check that the nodes can reach Docker Hub (they must download the image):
```
curl -sI https://registry-1.docker.io/v2/ | head -1
```
Anything with `401` or `200` is fine. A timeout means the VMs have no internet/DNS; fix that first.

## 1. Get the files onto the machine with kubectl

They live in this repo's `k8s/` folder, so on the machine where `kubectl` works:
```
git clone https://github.com/MamusIbebe/aircraft-predictive-maintenance.git   # or: git pull
cd aircraft-predictive-maintenance
```

## 2. Deploy

```
kubectl apply -f k8s/
```
This applies the three numbered files in `k8s/` (in name order, so the namespace comes first). The `samples/` and `optional/` subfolders are skipped because `-f` on a folder isn't recursive.
`apply` means "make the cluster look like this file". Running it again is safe; it only changes what's different.

## 3. Watch it come up

```
kubectl -n engine-api get pods -w
```
You'll see `ContainerCreating` for 1 to 3 minutes the first time (each node downloads ~420 MB), then `Running` with `READY 0/1`, then `1/1` once `/health` answers. Press **Ctrl+C** when both pods show `1/1 Running`.

```
kubectl -n engine-api get deploy,svc,pods -o wide
```
The `-o wide` column `NODE` shows which VM each pod landed on. Ideally they're on different workers.

## 4. Test it

Replace `NODE_IP` with the INTERNAL-IP from step 0. Works from your laptop too, as long as it's on the same network as the VMs.

```
curl http://NODE_IP:30080/health
```
→ `{"status":"ok"}`

```
curl http://NODE_IP:30080/predict/fleet-engine/34
```
→ `{"engine_id":34,"flights_so_far":203,"predicted_flights_left":5.3,"status":"CRITICAL: ground and schedule maintenance now"}`

Now act like an airline system posting live sensor data:
```
curl -X POST http://NODE_IP:30080/predict \
  -H "Content-Type: application/json" \
  -d @k8s/samples/engine34.json
```
→ `{"engine_id":"ENG-34","predicted_flights_left":5.3,"status":"CRITICAL: ..."}`

And open **http://NODE_IP:30080/docs** in a browser. That's the Swagger UI, which you can demo live in an interview ("Try it out" on `/predict/fleet-engine/{engine_id}` with 34).

Try a healthy engine for contrast: `curl http://NODE_IP:30080/predict/fleet-engine/1`.

## 5. See Kubernetes do its job (the fun part, and great interview material)

**Self-healing.** Delete a pod and watch a replacement appear:
```
kubectl -n engine-api delete pod -l app=engine-api --wait=false
kubectl -n engine-api get pods -w
```
While that happens, run `curl http://NODE_IP:30080/health` a few times. Because of the readiness probe, traffic only goes to pods that are ready.

**Load balancing.** Look at which pod answered:
```
kubectl -n engine-api logs -l app=engine-api --prefix --tail=5
```
Run a few curls first; you'll see requests spread over both pods.

**Scaling.**
```
kubectl -n engine-api scale deploy engine-api --replicas=3
kubectl -n engine-api get pods
kubectl -n engine-api scale deploy engine-api --replicas=2
```

**Rolling update and rollback** (for later, when CI pushes a new tag):
```
kubectl -n engine-api set image deploy/engine-api engine-api=docker.io/mamus080/engine-api:<new-commit-sha>
kubectl -n engine-api rollout status deploy/engine-api
kubectl -n engine-api rollout history deploy/engine-api
kubectl -n engine-api rollout undo deploy/engine-api      # back to the previous version
```
`maxUnavailable: 0` means users never see downtime during the swap.

## 6. Optional: a real IP on port 80 instead of :30080

- **k3s**: just `kubectl apply -f k8s/optional/service-loadbalancer.yaml`, then `kubectl -n engine-api get svc engine-api-lb` and use the `EXTERNAL-IP`.
- **kubeadm**: install MetalLB first and give it a few unused IPs from your home router's range (outside the DHCP pool). Then apply the same file. Ask me and I'll write that step.

## 7. Clean up (when you're done)

```
kubectl delete namespace engine-api
```
Deletes the Deployment, pods and Services in one go.

---

## If something goes wrong

Start with these two; they explain 90% of problems:
```
kubectl -n engine-api describe pod -l app=engine-api     # read the "Events" at the bottom
kubectl -n engine-api logs -l app=engine-api --tail=50
```

| You see | It means | Fix |
|---|---|---|
| `ImagePullBackOff` / `ErrImagePull` | the node can't download from Docker Hub | check DNS/internet on that VM (`curl -sI https://registry-1.docker.io/v2/`); if it says `toomanyrequests`, Docker Hub's anonymous pull limit, wait or add a pull secret |
| `Pending`, event says `Insufficient memory` or `Insufficient cpu` | no worker has 512 MiB / 0.25 CPU free | give the VMs more RAM, or lower `replicas` to 1 |
| `Pending`, event says `untolerated taint` | only a control-plane node exists and it's tainted | single-node lab: `kubectl taint nodes --all node-role.kubernetes.io/control-plane-` |
| `CrashLoopBackOff` | the app starts then dies | `kubectl -n engine-api logs <pod> --previous` and paste me the error |
| `OOMKilled` in `describe` | used more than 1 GiB | raise `limits.memory` to `1536Mi` (unlikely: it used ~260 MB in my test) |
| `curl` to `:30080` times out, but pods are `1/1` | a firewall on the node VM | RHEL: `sudo firewall-cmd --add-port=30080/tcp --permanent && sudo firewall-cmd --reload` (on every node) |
| `container has runAsNonRoot and image has non-numeric user` | `runAsUser: 1000` was removed | keep `runAsUser: 1000` in the Deployment |

Test from *inside* the cluster to tell "app is broken" apart from "network is broken":
```
kubectl -n engine-api run tmp --rm -it --image=curlimages/curl --restart=Never -- curl -s engine-api:8000/health
```
If that works but `NODE_IP:30080` doesn't, it's a firewall or network issue, not Kubernetes.

---

## Interview lines

- "I deployed the containerized model to a self-built Kubernetes cluster on VMware: a 2-replica Deployment behind a NodePort Service, with startup, readiness and liveness probes on `/health`."
- "Readiness and liveness are different. Readiness takes a pod out of the load balancer while it's warming up or overloaded; liveness restarts it if it hangs. The startup probe gives PyTorch time to load the model so liveness doesn't kill it during boot."
- "I sized it from measurement: the pod uses about 260 MB, so I requested 512 MiB and capped it at 1 GiB."
- "The image tag is pinned to the git commit SHA that CI built, so every pod runs the same code and `kubectl rollout undo` gives a clean rollback."
- "The pods run as a non-root user with all Linux capabilities dropped and privilege escalation blocked."
- **Next step I'd take:** GitOps with Argo CD, so a merge to `main` → GitHub Actions builds and pushes `engine-api:<sha>` → updates the tag in `k8s/01-deployment.yaml` → Argo CD syncs the cluster. Then a HorizontalPodAutoscaler on CPU, and Prometheus scraping request latency.
