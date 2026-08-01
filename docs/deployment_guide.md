# 🚀 Deployment Guide (AWS & Docker)

OmniDoc AI is fully containerized using Docker and is built to be deployed on an AWS EC2 instance. This guide covers the production deployment lifecycle.

## 1. Building the Docker Images
The application is split into two containers: the Next.js Frontend and the FastAPI Backend.

To build the images locally for production, run:
```bash
docker build -t your-dockerhub-username/rag-frontend:latest ./frontend
docker build -t your-dockerhub-username/rag-backend:latest ./backend
```

## 2. Pushing to Docker Hub
Push the built images to your Docker Hub repository so they can be pulled by the AWS server.
```bash
docker push your-dockerhub-username/rag-frontend:latest
docker push your-dockerhub-username/rag-backend:latest
```

## 3. Provisioning the AWS EC2 Instance
1. Launch a new **Ubuntu 22.04 LTS** instance on AWS EC2.
2. Select an instance type with at least 2GB RAM (e.g., `t3.small` or `t2.medium`).
3. Configure the Security Group to allow inbound traffic on:
   - Port 22 (SSH)
   - Port 80 (HTTP)
   - Port 443 (HTTPS - optional but recommended)

## 4. Server Configuration
SSH into your AWS instance and install Docker:
```bash
sudo apt update
sudo apt install docker.io docker-compose-v2 -y
```

Create a `.env` file on the server with your production secrets:
```bash
MISTRAL_API_KEY=...
GEMINI_API_KEY=...
QDRANT_URL=...
QDRANT_API_KEY=...
DATABASE_URL=...
```

Create the `docker-compose.yml` file on the server:
```yaml
services:
  backend:
    image: your-dockerhub-username/rag-backend:latest
    ports:
      - "8000:8000"
    env_file:
      - .env

  frontend:
    image: your-dockerhub-username/rag-frontend:latest
    ports:
      - "80:3000"
    environment:
      - BACKEND_API_URL=http://backend:8000
    depends_on:
      - backend
```

## 5. Deploying and Updating
To start the application, or to deploy updates after pushing new images to Docker Hub, simply run:
```bash
sudo docker compose pull
sudo docker compose up -d
```
The application will safely restart and pull the latest code without downtime.
