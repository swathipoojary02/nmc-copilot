// Declarative pipeline: same gates as GitHub Actions + push to ECR + deploy agent to AgentCore.
pipeline {
  agent any
  options { timestamps(); disableConcurrentBuilds() }
  environment {
    AWS_REGION = 'us-east-1'
    ECR_REPO   = "${env.AWS_ACCOUNT_ID}.dkr.ecr.us-east-1.amazonaws.com/ups-copilot"
    IMAGE_TAG  = "${env.GIT_COMMIT.take(7)}"
    LLM_PROVIDER = 'mock'
  }
  stages {
    stage('Setup') {
      steps { sh 'python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt' }
    }
    stage('Lint & Security') {
      parallel {
        stage('ruff')      { steps { sh '. .venv/bin/activate && ruff check app mcp_server evals tests' } }
        stage('bandit')    { steps { sh '. .venv/bin/activate && bandit -q -r app mcp_server -ll --skip B104,B608' } }
        stage('pip-audit') { steps { sh '. .venv/bin/activate && pip-audit -r requirements.txt' } }
      }
    }
    stage('Unit tests') {
      steps { sh '. .venv/bin/activate && pytest -q --junitxml=reports/junit.xml' }
      post { always { junit 'reports/junit.xml' } }
    }
    stage('Eval gate') {
      steps { sh '. .venv/bin/activate && python -m evals.run_evals' }
      post { always { archiveArtifacts artifacts: 'eval_report.json', allowEmptyArchive: true } }
    }
    stage('Build & scan image') {
      steps {
        sh "docker build -t ${ECR_REPO}:${IMAGE_TAG} ."
        sh "trivy image --exit-code 1 --severity CRITICAL,HIGH ${ECR_REPO}:${IMAGE_TAG}"
      }
    }
    stage('Push to ECR') {
      when { branch 'main' }
      steps {
        withAWS(region: "${AWS_REGION}", role: 'jenkins-deployer') {
          sh "aws ecr get-login-password | docker login --username AWS --password-stdin ${ECR_REPO.split('/')[0]}"
          sh "docker push ${ECR_REPO}:${IMAGE_TAG}"
        }
      }
    }
    stage('Deploy agent to AgentCore') {
      when { branch 'main' }
      input { message 'Deploy to AgentCore Runtime?' }
      steps {
        withAWS(region: "${AWS_REGION}", role: 'jenkins-deployer') {
          sh '. .venv/bin/activate && pip install bedrock-agentcore-starter-toolkit && agentcore launch'
        }
      }
    }
  }
  post { always { cleanWs() } }
}
