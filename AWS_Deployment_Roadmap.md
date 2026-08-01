# 🌩️ Complete Roadmap: Deploying OmniDoc AI to AWS using Docker

This roadmap is an educational walkthrough covering the entire deployment lifecycle of a full-stack Next.js and FastAPI application. By the end of this guide, you will have successfully containerized your app, published it to the cloud, and deployed it live on an Amazon Web Services (AWS) EC2 instance.

---

## Phase 1: Containerizing the Codebase
Before deploying, we must teach Docker how to package the frontend and backend into isolated "containers."

### 1. Backend Docker Setup (`backend/Dockerfile`)
Create this file to define the Python environment and run the FastAPI server:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 2. Frontend Docker Setup (`frontend/Dockerfile`)
Create this file to build the Next.js React application for production:
```dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build
EXPOSE 3000
CMD ["npm", "start"]
```

### 3. Creating the `.dockerignore` files
In both the `frontend/` and `backend/` folders, create a `.dockerignore` file. This prevents heavy, unnecessary files from slowing down the build process:
```text
node_modules/
.venv/
.next/
__pycache__/
.env
```

---

## Phase 2: Building and Pushing to Docker Hub
We will now build the images on your local Windows PC and upload them to Docker Hub (the "App Store" for Docker containers).

1. **Log in to Docker:**
   Open your terminal and run:
   ```bash
   docker login
   ```
   *(Enter your Docker Hub username `soumyadip0maji` and your password).*

2. **Build the Images:**
   We tag (`-t`) the images with your username so Docker Hub accepts them.
   ```bash
   docker build -t soumyadip0maji/rag-frontend:latest ./frontend
   docker build -t soumyadip0maji/rag-backend:latest ./backend
   ```

3. **Push to the Cloud:**
   Upload the packaged images to the internet so AWS can download them later.
   ```bash
   docker push soumyadip0maji/rag-frontend:latest
   docker push soumyadip0maji/rag-backend:latest
   ```

---

## Phase 3: Provisioning the AWS EC2 Server
Now we rent a virtual server in the cloud to host the application.

1. **Launch the Instance:**
   - Log into the AWS Management Console.
   - Navigate to **EC2** and click **Launch Instance**.
   - **OS:** Choose **Ubuntu Server 22.04 LTS**.
   - **Instance Type:** Select **t2.medium** or **t3.medium** (AI apps and Next.js builds require more than 1GB of RAM).
   
2. **Configure Security Rules (Firewall):**
   - Check the boxes to **Allow SSH traffic** (Port 22).
   - Check **Allow HTTP traffic from the internet** (Port 80).
   
3. **Generate Key Pair (Optional):**
   - Click **Create new key pair** and download the `.pem` file to your computer if you want to connect via your local terminal.
   - Alternatively, you can select **Proceed without a key pair** if you prefer to use the browser-based AWS terminal.
   - Click **Launch Instance**.

---

## Phase 4: Connecting and Deploying on AWS
It's time to connect to your new server and bring the app to life.

### 1. Connect to the Server
You have two ways to access your server's terminal:

**Option A: AWS EC2 Instance Connect (No Downloads Required)**
1. Go to the AWS EC2 Dashboard.
2. Select your newly created instance.
3. Click the **Connect** button at the top of the screen.
4. Under the "EC2 Instance Connect" tab, click **Connect**. A terminal window will instantly open directly inside your web browser!

**Option B: Connect via Local Terminal (SSH with .pem key)**
If you downloaded a `.pem` key, open your local PC terminal (in the folder where the key was saved) and securely connect:
```bash
ssh -i "your-key.pem" ubuntu@<YOUR_EC2_PUBLIC_IP>
```

### 2. Install Docker on AWS
Once you see the green `ubuntu@ip-...` prompt, install Docker:
```bash
sudo apt update
sudo apt install docker.io docker-compose-v2 -y
```

### 3. Create the Production Configuration
We need to tell the server how to run the frontend and backend together. Create a new file on the server:
```bash
nano docker-compose.yml
```
Paste this configuration (it maps port 80 to your frontend, and connects the two containers via an internal network):
```yaml
services:
  backend:
    image: soumyadip0maji/rag-backend:latest
    ports:
      - "8000:8000"
    env_file:
      - .env

  frontend:
    image: soumyadip0maji/rag-frontend:latest
    ports:
      - "80:3000"
    environment:
      - BACKEND_API_URL=http://backend:8000
    depends_on:
      - backend
```
*(Save and exit by pressing `Ctrl+O`, `Enter`, and `Ctrl+X`).*

Next, create the `.env` file for your backend secrets:
```bash
nano .env
```
*(Paste your API keys inside, then save and exit).*

### 4. Deploy the Application
Finally, command Docker to pull your images from Docker Hub and start the engines!
```bash
sudo docker compose pull
sudo docker compose up -d
```

> [!TIP]
> The `-d` flag runs the server in "detached" mode, meaning the app stays online even after you close the terminal!

---

## Phase 5: Setting up a Custom Domain (Optional)
If you do not want to use your raw AWS IP address (e.g., `http://13.233.98.151`), you have two ways to get a better link:

### 1. The Free AWS Public DNS Link
AWS automatically creates a long (but permanent) link for your server.
1. Go to your EC2 Dashboard.
2. Click on your instance.
3. Find the **Public IPv4 DNS** field (it looks something like `ec2-13-233-98-151.ap-south-1.compute.amazonaws.com`).
4. You can use this link to access your app from anywhere!

### 2. Buying a Real Custom Domain (e.g., my-app.com)
To get a professional domain name, follow these steps:
1. **Get an Elastic IP (Highly Recommended):** AWS changes your server's IP address every time you restart it. Go to the EC2 Dashboard -> **Elastic IPs** -> **Allocate**, and attach it to your instance. This gives your server a permanent IP address that never changes.
2. **Buy a Domain:** Purchase a domain from AWS Route 53, GoDaddy, or Namecheap.
3. **Configure DNS Records:** Go to the DNS settings of where you bought your domain, and create an **"A Record"**.
   - **Name/Host:** `@` (or leave blank)
   - **Value/Target:** Your permanent Elastic IP Address (e.g., `13.233.98.151`)
4. Wait about 10-15 minutes for the internet to update, and your custom link will now open your app!

> [!NOTE]
> Because we mapped port 80 to 3000 in our `docker-compose.yml`, you **do not** need to type `:3000` at the end of your link! You can simply type `http://13.233.98.151` or `http://my-app.com`.

---

## Phase 6: Securing Your App (Fixing the "Not Secure" Warning)
When you access your application using an IP address (like `http://13.233.98.151`), your web browser will show a **"Not Secure"** warning next to the URL. 

This is completely normal! Browsers display this warning for **any** website that uses standard `http://` instead of encrypted `https://`. 

**How to get the Secure Padlock (HTTPS):**
You cannot get an SSL Certificate for a raw IP address. To make your website secure, you must:
1. Buy a custom domain name (as explained in Phase 5).
2. Point your domain to your AWS Elastic IP.
3. Install a Reverse Proxy (like **Nginx** or **Caddy**) on your server.
4. Use a free service like **Let's Encrypt (Certbot)** to automatically generate an SSL Certificate for your domain.

Once configured, your app will load on `https://your-domain.com` and the browser will show the secure padlock!
