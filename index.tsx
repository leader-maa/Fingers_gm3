
import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import * as THREE from 'three';
import { FilesetResolver, HandLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/+esm';

// --- CONFIGURATION ---
const PARTICLE_COUNT = 15000;
const CANVAS_WIDTH = 1024;
const CANVAS_HEIGHT = 512;
const DEPTH_VARIANCE = 5;

// Text definitions
const TEXT_CONFIG = {
  1: { text: "金大宝", color: new THREE.Color(1.0, 0.84, 0.0) }, // Gold
  2: { text: "要当", color: new THREE.Color(1.0, 1.0, 1.0) }, // White
  3: { text: "小皇帝", color: new THREE.Color(1.0, 0.2, 0.2) }  // Red
};

const App = () => {
  const mountRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [loading, setLoading] = useState(true);
  const [status, setStatus] = useState("正在初始化 AI...");
  const [handDetected, setHandDetected] = useState(false);
  const [currentGestureName, setCurrentGestureName] = useState("无");

  // Refs for persistent objects across renders
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const particlesRef = useRef<THREE.Points | null>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  
  // Logic state
  const targetPositionsRef = useRef<Float32Array>(new Float32Array(PARTICLE_COUNT * 3));
  const particleSystemState = useRef({
    mode: 'scatter', // 'scatter' | 'text' | 'explode'
    handDistance: 0.5, // 0 to 1
    activeTextId: 0,
    explosionTime: 0
  });

  useEffect(() => {
    let animationFrameId: number;

    const setup = async () => {
      // 1. Setup Vision (MediaPipe)
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
        );
        handLandmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numHands: 2
        });
        setStatus("正在启动摄像头...");
      } catch (e) {
        console.error("Failed to load MediaPipe", e);
        setStatus("AI 加载失败，请检查控制台。");
        return;
      }

      // 2. Setup Camera
      if (videoRef.current) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ 
                video: { width: 1280, height: 720 } 
            });
            videoRef.current.srcObject = stream;
            await new Promise((resolve) => {
                videoRef.current!.onloadedmetadata = () => {
                    videoRef.current!.play();
                    resolve(true);
                };
            });
        } catch (e) {
            console.error("Camera access denied", e);
            setStatus("需要摄像头权限。");
            return;
        }
      }

      setLoading(false);

      // 3. Setup Three.js
      if (!mountRef.current) return;
      
      // Scene
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x050505); // Dark background for contrast
      sceneRef.current = scene;

      // Camera
      const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
      camera.position.z = 60;
      cameraRef.current = camera;

      // Renderer
      const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      renderer.setSize(window.innerWidth, window.innerHeight);
      renderer.setPixelRatio(window.devicePixelRatio);
      mountRef.current.appendChild(renderer.domElement);
      rendererRef.current = renderer;

      // Particles
      createParticles(scene);

      // Handle Resize
      const handleResize = () => {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
      };
      window.addEventListener('resize', handleResize);

      // 4. Start Loop
      let lastVideoTime = -1;

      const render = () => {
        animationFrameId = requestAnimationFrame(render);
        const startTimeMs = performance.now();

        // Process Vision
        if (videoRef.current && videoRef.current.currentTime !== lastVideoTime && handLandmarkerRef.current) {
          lastVideoTime = videoRef.current.currentTime;
          const detections = handLandmarkerRef.current.detectForVideo(videoRef.current, startTimeMs);
          processGestures(detections);
          setHandDetected(detections.landmarks && detections.landmarks.length > 0);
        }

        updateParticles();
        renderer.render(scene, camera);
      };
      render();

      return () => {
        window.removeEventListener('resize', handleResize);
        cancelAnimationFrame(animationFrameId);
        mountRef.current?.removeChild(renderer.domElement);
        // clean up video stream
        if (videoRef.current && videoRef.current.srcObject) {
            const stream = videoRef.current.srcObject as MediaStream;
            stream.getTracks().forEach(track => track.stop());
        }
      };
    };

    setup();
  }, []);

  // --- Particle Creation ---
  const createParticles = (scene: THREE.Scene) => {
    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(PARTICLE_COUNT * 3);
    const colors = new Float32Array(PARTICLE_COUNT * 3);

    // Initial random positions
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      positions[i * 3] = (Math.random() - 0.5) * 100;
      positions[i * 3 + 1] = (Math.random() - 0.5) * 100;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 100;

      const color = new THREE.Color(0x00ffff);
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
    }

    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const material = new THREE.PointsMaterial({
      size: 0.6,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
      depthTest: false,
      transparent: true,
      opacity: 0.8
    });

    const particles = new THREE.Points(geometry, material);
    particlesRef.current = particles;
    scene.add(particles);

    // Initialize scatter targets
    calculateScatterTargets();
  };

  // --- Logic Functions ---

  const calculateScatterTargets = () => {
    const targets = targetPositionsRef.current;
    // Base spread + hand control
    const spread = 25 + (particleSystemState.current.handDistance * 60);

    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos((Math.random() * 2) - 1);
      const r = Math.pow(Math.random(), 1/3) * spread;

      targets[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      targets[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      targets[i * 3 + 2] = r * Math.cos(phi);
    }
  };

  const calculateExplosionTargets = () => {
    const targets = targetPositionsRef.current;
    // Huge spread for explosion
    const spread = 200; 

    for (let i = 0; i < PARTICLE_COUNT; i++) {
        // Explode outwards from center based on current position index roughly
        // We use random sphere but much larger
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos((Math.random() * 2) - 1);
        const r = 80 + Math.random() * spread;

        targets[i * 3] = r * Math.sin(phi) * Math.cos(theta);
        targets[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
        targets[i * 3 + 2] = r * Math.cos(phi);
    }
  };

  const calculateTextTargets = (textId: number) => {
    if (!TEXT_CONFIG[textId]) return;
    const text = TEXT_CONFIG[textId].text;

    const canvas = document.createElement('canvas');
    canvas.width = CANVAS_WIDTH;
    canvas.height = CANVAS_HEIGHT;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 160px "Microsoft YaHei", "SimHei", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2);

    const imageData = ctx.getImageData(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    const data = imageData.data;
    const validPixels: number[] = [];

    for (let i = 0; i < CANVAS_HEIGHT; i += 3) {
      for (let j = 0; j < CANVAS_WIDTH; j += 3) {
        const index = (i * CANVAS_WIDTH + j) * 4;
        if (data[index] > 128) {
           validPixels.push(j, i);
        }
      }
    }

    const targets = targetPositionsRef.current;
    
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      if (validPixels.length > 0) {
        const randIdx = Math.floor(Math.random() * (validPixels.length / 2)) * 2;
        const x = validPixels[randIdx];
        const y = validPixels[randIdx + 1];

        targets[i * 3] = (x - CANVAS_WIDTH / 2) * 0.15; 
        targets[i * 3 + 1] = -(y - CANVAS_HEIGHT / 2) * 0.15;
        targets[i * 3 + 2] = (Math.random() - 0.5) * DEPTH_VARIANCE;
      } else {
        targets[i * 3] = (Math.random() - 0.5) * 50;
        targets[i * 3 + 1] = (Math.random() - 0.5) * 50;
        targets[i * 3 + 2] = 0;
      }
    }
  };

  const processGestures = (result: any) => {
    if (!result.landmarks || result.landmarks.length === 0) {
        setCurrentGestureName("无手势");
        return; 
    }

    const landmarks = result.landmarks[0];
    const wrist = landmarks[0];

    // Robust finger detection using Distance from Wrist
    // If Distance(Wrist, Tip) > Distance(Wrist, PIP_Joint), finger is extended.
    // Tips: 4, 8, 12, 16, 20. PIPs: 2, 6, 10, 14, 18.
    const isExtended = (tipIdx: number, pipIdx: number) => {
        const dTip = Math.hypot(landmarks[tipIdx].x - wrist.x, landmarks[tipIdx].y - wrist.y);
        const dPip = Math.hypot(landmarks[pipIdx].x - wrist.x, landmarks[pipIdx].y - wrist.y);
        return dTip > dPip; // Simple but effective rotation-invariant check
    };

    const thumbUp = isExtended(4, 2);
    const indexUp = isExtended(8, 6);
    const middleUp = isExtended(12, 10);
    const ringUp = isExtended(16, 14);
    const pinkyUp = isExtended(20, 18);

    let detectedGesture = 0;
    let gestureName = "未知";

    // Gesture Logic
    if (indexUp && !middleUp && !ringUp && !pinkyUp) {
        detectedGesture = 1;
        gestureName = "1 - 金大宝";
    }
    else if (indexUp && middleUp && !ringUp && !pinkyUp) {
        detectedGesture = 2;
        gestureName = "2 - 要当";
    }
    // New Logic: Middle + Ring + Pinky Up (Index Down)
    else if (!indexUp && middleUp && ringUp && pinkyUp) {
        detectedGesture = 3; 
        gestureName = "3 - 小皇帝";
    } 
    // Explode: Open hand (all 5)
    else if (indexUp && middleUp && ringUp && pinkyUp && thumbUp) {
        detectedGesture = 5; 
        gestureName = "5 - 爆炸扩散";
    }
    else {
        gestureName = "自由模式";
    }

    setCurrentGestureName(gestureName);

    // Apply Gesture State
    if (detectedGesture === 5) {
        // Explosion Mode
        if (particleSystemState.current.mode !== 'explode') {
            particleSystemState.current.mode = 'explode';
            calculateExplosionTargets();
            // Flash Bright Color
            updateColors(new THREE.Color(0.8, 1.0, 1.0)); 
        }
    } else if (detectedGesture >= 1 && detectedGesture <= 3) {
        // Text Mode
        if (particleSystemState.current.mode !== 'text' || particleSystemState.current.activeTextId !== detectedGesture) {
            particleSystemState.current.mode = 'text';
            particleSystemState.current.activeTextId = detectedGesture;
            calculateTextTargets(detectedGesture);
            updateColors(TEXT_CONFIG[detectedGesture].color);
        }
    } else {
        // Scatter Mode
        if (particleSystemState.current.mode !== 'scatter') {
            particleSystemState.current.mode = 'scatter';
            updateColors(new THREE.Color(0.2, 0.6, 1.0));
            calculateScatterTargets();
        }
    }

    // Handle Two Hand Expansion (Only in scatter mode)
    if (result.landmarks.length === 2 && particleSystemState.current.mode === 'scatter') {
        const hand1Wrist = result.landmarks[0][0];
        const hand2Wrist = result.landmarks[1][0];
        
        const dx = hand1Wrist.x - hand2Wrist.x;
        const dy = hand1Wrist.y - hand2Wrist.y;
        const dist = Math.sqrt(dx*dx + dy*dy);
        
        particleSystemState.current.handDistance += (dist - particleSystemState.current.handDistance) * 0.1;
        calculateScatterTargets(); 
    } else if (particleSystemState.current.mode === 'scatter') {
        const time = Date.now() * 0.001;
        particleSystemState.current.handDistance = 0.5 + Math.sin(time) * 0.2;
        calculateScatterTargets();
    }
  };

  const updateColors = (targetColor: THREE.Color) => {
    if (!particlesRef.current) return;
    const geometry = particlesRef.current.geometry;
    const colors = geometry.attributes.color.array as Float32Array;

    for (let i = 0; i < PARTICLE_COUNT; i++) {
        colors[i * 3] = targetColor.r;
        colors[i * 3 + 1] = targetColor.g;
        colors[i * 3 + 2] = targetColor.b;
    }
    geometry.attributes.color.needsUpdate = true;
  };

  const updateParticles = () => {
    if (!particlesRef.current) return;

    const positions = particlesRef.current.geometry.attributes.position.array as Float32Array;
    const targets = targetPositionsRef.current;
    
    // Adjust speed based on mode
    let speed = 0.08;
    if (particleSystemState.current.mode === 'explode') speed = 0.15; // Fast explosion
    if (particleSystemState.current.mode === 'text') speed = 0.1;

    for (let i = 0; i < PARTICLE_COUNT; i++) {
        const px = positions[i * 3];
        const py = positions[i * 3 + 1];
        const pz = positions[i * 3 + 2];

        const tx = targets[i * 3];
        const ty = targets[i * 3 + 1];
        const tz = targets[i * 3 + 2];

        positions[i * 3] += (tx - px) * speed;
        positions[i * 3 + 1] += (ty - py) * speed;
        positions[i * 3 + 2] += (tz - pz) * speed;
        
        // Noise
        if (particleSystemState.current.mode === 'scatter') {
             positions[i * 3 + 1] += Math.sin(Date.now() * 0.001 + px * 0.1) * 0.02;
        }
    }

    particlesRef.current.geometry.attributes.position.needsUpdate = true;
    
    // Rotation logic
    if (particleSystemState.current.mode === 'text') {
        particlesRef.current.rotation.y += (0 - particlesRef.current.rotation.y) * 0.1;
        particlesRef.current.rotation.x += (0 - particlesRef.current.rotation.x) * 0.1;
    } else {
        particlesRef.current.rotation.y += 0.002;
    }
  };

  return (
    <div ref={mountRef} style={{ width: '100vw', height: '100vh', position: 'relative', overflow: 'hidden', background: '#000' }}>
      {/* Video Preview */}
      <div style={{
          position: 'absolute',
          bottom: '30px',
          right: '30px',
          width: '320px',
          height: '240px',
          borderRadius: '16px',
          overflow: 'hidden',
          zIndex: 20,
          border: handDetected ? '4px solid #00ff00' : '4px solid rgba(255,255,255,0.2)',
          boxShadow: '0 8px 32px rgba(0,0,0,0.5)',
          background: '#222'
      }}>
        <video
            ref={videoRef}
            style={{
                width: '100%',
                height: '100%',
                objectFit: 'cover',
                transform: 'scaleX(-1)'
            }}
            playsInline
            muted
        />
        <div style={{
            position: 'absolute',
            bottom: '8px',
            left: '12px',
            right: '12px',
            display: 'flex',
            justifyContent: 'space-between',
            color: 'white',
            fontSize: '12px',
            fontWeight: 'bold',
            textShadow: '0 1px 2px black',
            pointerEvents: 'none'
        }}>
            <span>{handDetected ? '🖐️ 已检测到' : '📷 寻找手势...'}</span>
            <span style={{color: '#00ff00'}}>{currentGestureName}</span>
        </div>
      </div>
      
      {loading && <div id="loading">{status}</div>}
      
      {/* Instructions Removed as requested */}
    </div>
  );
};

const root = createRoot(document.getElementById('root')!);
root.render(<App />);
