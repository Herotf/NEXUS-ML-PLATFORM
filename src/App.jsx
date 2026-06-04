import { useState, useEffect, useRef, useCallback } from "react";
import {
  LineChart, Line, AreaChart, Area, RadarChart, Radar, PolarGrid,
  PolarAngleAxis, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ScatterChart, Scatter, ZAxis, Legend
} from "recharts";

const MODELS = [
  { id: "transformer", name: "Transformer XL", accuracy: 94.2, f1: 92.8, params: "340M", latency: 12, type: "NLP" },
  { id: "resnet", name: "ResNet-152", accuracy: 91.7, f1: 90.1, params: "60M", latency: 8, type: "Vision" },
  { id: "bert", name: "BERT-Large", accuracy: 96.1, f1: 95.3, params: "340M", latency: 18, type: "NLP" },
  { id: "yolo", name: "YOLOv8-X", accuracy: 89.4, f1: 88.6, params: "68M", latency: 4, type: "Detection" },
  { id: "gpt", name: "GPT-4 Fine-tuned", accuracy: 97.3, f1: 96.8, params: "1.7T", latency: 35, type: "LLM" },
];

const generateTrainingData = () =>
  Array.from({ length: 50 }, (_, i) => ({
    epoch: i + 1,
    trainLoss: Math.max(0.05, 2.4 * Math.exp(-i * 0.09) + (Math.random() - 0.5) * 0.08),
    valLoss: Math.max(0.08, 2.6 * Math.exp(-i * 0.085) + (Math.random() - 0.5) * 0.12),
    trainAcc: Math.min(99, 30 + 68 * (1 - Math.exp(-i * 0.09)) + (Math.random() - 0.5) * 1.5),
    valAcc: Math.min(97, 28 + 65 * (1 - Math.exp(-i * 0.082)) + (Math.random() - 0.5) * 2),
    lr: 0.001 * Math.exp(-i * 0.04),
  }));

const generateScatterData = () =>
  Array.from({ length: 80 }, () => ({
    x: Math.random() * 100,
    y: Math.random() * 100,
    z: Math.random() * 40 + 10,
    cluster: Math.floor(Math.random() * 4),
  }));

const CLUSTER_COLORS = ["#00f5d4", "#f72585", "#7209b7", "#4cc9f0"];

const radarData = [
  { metric: "Accuracy", A: 94, B: 88, fullMark: 100 },
  { metric: "Precision", A: 92, B: 85, fullMark: 100 },
  { metric: "Recall", A: 91, B: 89, fullMark: 100 },
  { metric: "F1-Score", A: 93, B: 87, fullMark: 100 },
  { metric: "AUC-ROC", A: 96, B: 91, fullMark: 100 },
  { metric: "Speed", A: 78, B: 95, fullMark: 100 },
];

const TABS = ["Overview", "Training", "Models", "AI Assistant", "Embeddings"];

const GLASS = {
  background: "rgba(10,12,20,0.85)",
  border: "1px solid rgba(0,245,212,0.15)",
  borderRadius: "12px",
  backdropFilter: "blur(12px)",
};

const ACCENT = "#00f5d4";
const ACCENT2 = "#f72585";
const PURPLE = "#7209b7";
const BLUE = "#4cc9f0";

const MetricCard = ({ label, value, unit, delta, color = ACCENT }) => (
  <div style={{
    ...GLASS,
    padding: "20px",
    position: "relative",
    overflow: "hidden",
    minWidth: 0,
  }}>
    <div style={{
      position: "absolute", top: 0, left: 0, right: 0, height: "2px",
      background: `linear-gradient(90deg, transparent, ${color}, transparent)`
    }} />
    <div style={{ fontSize: 11, color: "rgba(255,255,255,0.45)", letterSpacing: "0.12em", textTransform: "uppercase", marginBottom: 8 }}>
      {label}
    </div>
    <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
      <span style={{ fontSize: 28, fontWeight: 700, color, fontFamily: "'Space Mono', monospace" }}>{value}</span>
      {unit && <span style={{ fontSize: 13, color: "rgba(255,255,255,0.4)" }}>{unit}</span>}
    </div>
    {delta !== undefined && (
      <div style={{ marginTop: 6, fontSize: 12, color: delta >= 0 ? "#00f5d4" : "#f72585" }}>
        {delta >= 0 ? "▲" : "▼"} {Math.abs(delta)}% vs last epoch
      </div>
    )}
  </div>
);

const NeuralNetViz = () => {
  const layers = [3, 5, 6, 5, 3, 1];
  const layerLabels = ["Input", "Dense 1", "Dense 2", "Dense 3", "Dense 4", "Output"];
  const W = 480, H = 220;
  const maxN = Math.max(...layers);
  const xStep = W / (layers.length - 1);
  const nodeR = 9;
  const [activeNode, setActiveNode] = useState(null);

  const nodes = layers.map((n, li) => {
    const x = li * xStep + 20;
    return Array.from({ length: n }, (_, ni) => ({
      x, y: ((ni + 1) * H) / (n + 1),
      li, ni, id: `${li}-${ni}`
    }));
  });

  const allNodes = nodes.flat();
  const edges = [];
  for (let li = 0; li < layers.length - 1; li++) {
    for (const a of nodes[li]) {
      for (const b of nodes[li + 1]) {
        const active = activeNode && (activeNode.id === a.id || activeNode.id === b.id);
        edges.push({ x1: a.x, y1: a.y, x2: b.x, y2: b.y, active });
      }
    }
  }

  return (
    <div style={{ ...GLASS, padding: "24px" }}>
      <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 16, letterSpacing: "0.1em" }}>
        NEURAL NETWORK ARCHITECTURE — Hover nodes to inspect connections
      </div>
      <svg width="100%" viewBox={`0 0 ${W + 40} ${H + 20}`} style={{ overflow: "visible" }}>
        {edges.map((e, i) => (
          <line key={i} x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2}
            stroke={e.active ? ACCENT : "rgba(0,245,212,0.07)"}
            strokeWidth={e.active ? 1.5 : 0.5}
            style={{ transition: "stroke 0.2s, stroke-width 0.2s" }}
          />
        ))}
        {allNodes.map(n => (
          <g key={n.id} style={{ cursor: "pointer" }}
            onMouseEnter={() => setActiveNode(n)}
            onMouseLeave={() => setActiveNode(null)}>
            <circle cx={n.x} cy={n.y} r={nodeR + 4} fill="transparent" />
            <circle cx={n.x} cy={n.y} r={nodeR}
              fill={activeNode?.id === n.id ? ACCENT : "rgba(0,245,212,0.12)"}
              stroke={activeNode?.id === n.id ? ACCENT : "rgba(0,245,212,0.5)"}
              strokeWidth={1.5}
              style={{ transition: "fill 0.2s" }}
            />
          </g>
        ))}
        {nodes.map((layer, li) => (
          <text key={li} x={layer[0].x} y={H + 18} textAnchor="middle"
            fill="rgba(255,255,255,0.3)" fontSize={9} fontFamily="'Space Mono', monospace">
            {layerLabels[li]}
          </text>
        ))}
      </svg>
      <div style={{ display: "flex", gap: 16, marginTop: 8, flexWrap: "wrap" }}>
        {layers.map((n, i) => (
          <div key={i} style={{ fontSize: 11, color: "rgba(255,255,255,0.35)" }}>
            {layerLabels[i]}: <span style={{ color: ACCENT }}>{n}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

const ConfusionMatrix = () => {
  const labels = ["Cat", "Dog", "Bird", "Fish"];
  const matrix = [
    [142, 5, 2, 1],
    [4, 138, 3, 2],
    [3, 2, 145, 0],
    [1, 1, 0, 148],
  ];
  const maxVal = 150;

  return (
    <div style={{ ...GLASS, padding: "24px" }}>
      <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 16, letterSpacing: "0.1em" }}>
        CONFUSION MATRIX — Multi-class Classification
      </div>
      <div style={{ overflowX: "auto" }}>
        <table style={{ borderCollapse: "collapse", width: "100%" }}>
          <thead>
            <tr>
              <td style={{ width: 60, fontSize: 10, color: "rgba(255,255,255,0.3)", padding: "4px 8px", fontFamily: "'Space Mono', monospace" }}>
                P\A
              </td>
              {labels.map(l => (
                <td key={l} style={{ textAlign: "center", fontSize: 11, color: ACCENT, padding: "4px 8px", fontFamily: "'Space Mono', monospace" }}>
                  {l}
                </td>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, ri) => (
              <tr key={ri}>
                <td style={{ fontSize: 11, color: ACCENT, padding: "4px 8px", fontFamily: "'Space Mono', monospace" }}>
                  {labels[ri]}
                </td>
                {row.map((val, ci) => {
                  const intensity = val / maxVal;
                  const isCorrect = ri === ci;
                  const bg = isCorrect
                    ? `rgba(0,245,212,${0.1 + intensity * 0.5})`
                    : `rgba(247,37,133,${intensity * 0.4})`;
                  return (
                    <td key={ci} style={{
                      textAlign: "center", padding: "10px 12px",
                      background: bg, border: "1px solid rgba(255,255,255,0.05)",
                      fontSize: 14, fontWeight: 600,
                      color: isCorrect ? ACCENT : (val > 0 ? ACCENT2 : "rgba(255,255,255,0.2)"),
                      fontFamily: "'Space Mono', monospace",
                      transition: "all 0.2s",
                      cursor: "default",
                    }}>
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

const AIAssistant = () => {
  const [messages, setMessages] = useState([
    { role: "assistant", content: "Hello! I'm your ML Intelligence Assistant powered by Claude. Ask me anything about machine learning, deep learning, model architectures, training strategies, or data science best practices." }
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [streamText, setStreamText] = useState("");
  const bottomRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamText]);

  const SYSTEM_PROMPT = `You are an expert ML/AI Engineer assistant embedded in a professional AI Intelligence Platform. 
You have deep expertise in: deep learning, transformers, computer vision, NLP, MLOps, data science, PyTorch, TensorFlow, scikit-learn, model optimization, and production ML systems.
Keep answers concise, technical, and precise. Use markdown-style formatting with bullet points and code snippets where helpful.
Always be professional, insightful, and impressive — this is a portfolio demo for a senior ML engineer role.`;

  const send = useCallback(async () => {
    const trimmed = input.trim();
    if (!trimmed || loading) return;

    const newMessages = [...messages, { role: "user", content: trimmed }];
    setMessages(newMessages);
    setInput("");
    setLoading(true);
    setStreamText("");

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "claude-sonnet-4-20250514",
          max_tokens: 1000,
          system: SYSTEM_PROMPT,
          messages: newMessages.map(m => ({ role: m.role, content: m.content })),
        }),
      });

      const data = await res.json();
      const reply = data.content?.map(b => b.text || "").join("") || "Sorry, I couldn't process that.";
      setMessages(prev => [...prev, { role: "assistant", content: reply }]);
    } catch (e) {
      setMessages(prev => [...prev, { role: "assistant", content: "⚠️ Connection error. Please check your API configuration." }]);
    } finally {
      setLoading(false);
      setStreamText("");
      setTimeout(() => inputRef.current?.focus(), 100);
    }
  }, [input, loading, messages]);

  const suggestions = [
    "Explain attention mechanism in transformers",
    "How does batch normalization work?",
    "Best practices for preventing overfitting",
    "When to use LSTM vs Transformer?",
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "600px", ...GLASS }}>
      <div style={{
        padding: "16px 20px", borderBottom: "1px solid rgba(0,245,212,0.1)",
        display: "flex", alignItems: "center", gap: 10
      }}>
        <div style={{
          width: 8, height: 8, borderRadius: "50%", background: ACCENT,
          boxShadow: `0 0 8px ${ACCENT}`, animation: "pulse 2s infinite"
        }} />
        <span style={{ fontSize: 12, color: ACCENT, fontFamily: "'Space Mono', monospace", letterSpacing: "0.1em" }}>
          ML INTELLIGENCE ASSISTANT — Powered by Claude
        </span>
      </div>

      <div style={{ flex: 1, overflowY: "auto", padding: "20px", display: "flex", flexDirection: "column", gap: 14 }}>
        {messages.map((msg, i) => (
          <div key={i} style={{
            display: "flex",
            justifyContent: msg.role === "user" ? "flex-end" : "flex-start",
            gap: 10,
          }}>
            {msg.role === "assistant" && (
              <div style={{
                width: 28, height: 28, borderRadius: "50%", flexShrink: 0,
                background: `linear-gradient(135deg, ${ACCENT}, ${PURPLE})`,
                display: "flex", alignItems: "center", justifyContent: "center",
                fontSize: 12, fontWeight: 700, color: "#000"
              }}>AI</div>
            )}
            <div style={{
              maxWidth: "78%", padding: "12px 16px", borderRadius: 10,
              background: msg.role === "user"
                ? `rgba(0,245,212,0.12)`
                : "rgba(255,255,255,0.05)",
              border: msg.role === "user"
                ? `1px solid rgba(0,245,212,0.3)`
                : "1px solid rgba(255,255,255,0.07)",
              fontSize: 13.5,
              color: "rgba(255,255,255,0.88)",
              lineHeight: 1.65,
              whiteSpace: "pre-wrap",
              fontFamily: msg.role === "assistant" ? "inherit" : "'Space Mono', monospace",
            }}>
              {msg.content}
            </div>
          </div>
        ))}

        {loading && (
          <div style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
            <div style={{
              width: 28, height: 28, borderRadius: "50%", flexShrink: 0,
              background: `linear-gradient(135deg, ${ACCENT}, ${PURPLE})`,
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 12, fontWeight: 700, color: "#000"
            }}>AI</div>
            <div style={{
              padding: "14px 18px", borderRadius: 10,
              background: "rgba(255,255,255,0.05)",
              border: "1px solid rgba(255,255,255,0.07)",
            }}>
              <div style={{ display: "flex", gap: 5, alignItems: "center" }}>
                {[0, 1, 2].map(i => (
                  <div key={i} style={{
                    width: 6, height: 6, borderRadius: "50%", background: ACCENT,
                    animation: `bounce 1.2s ${i * 0.2}s infinite`
                  }} />
                ))}
              </div>
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {messages.length === 1 && (
        <div style={{ padding: "0 20px 12px", display: "flex", gap: 8, flexWrap: "wrap" }}>
          {suggestions.map((s, i) => (
            <button key={i} onClick={() => { setInput(s); setTimeout(() => inputRef.current?.focus(), 50); }}
              style={{
                background: "rgba(0,245,212,0.06)", border: "1px solid rgba(0,245,212,0.2)",
                color: "rgba(0,245,212,0.8)", borderRadius: 20, padding: "5px 12px",
                fontSize: 11, cursor: "pointer", fontFamily: "'Space Mono', monospace",
                transition: "all 0.2s",
              }}
              onMouseEnter={e => e.target.style.background = "rgba(0,245,212,0.15)"}
              onMouseLeave={e => e.target.style.background = "rgba(0,245,212,0.06)"}
            >{s}</button>
          ))}
        </div>
      )}

      <div style={{ padding: "12px 16px", borderTop: "1px solid rgba(0,245,212,0.1)", display: "flex", gap: 10 }}>
        <input ref={inputRef} value={input} onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === "Enter" && !e.shiftKey && send()}
          placeholder="Ask about ML architectures, training strategies, paper summaries..."
          style={{
            flex: 1, background: "rgba(255,255,255,0.04)", border: "1px solid rgba(0,245,212,0.2)",
            borderRadius: 8, padding: "11px 14px", color: "rgba(255,255,255,0.88)",
            fontSize: 13, outline: "none", fontFamily: "inherit",
          }}
        />
        <button onClick={send} disabled={loading || !input.trim()}
          style={{
            background: loading || !input.trim() ? "rgba(0,245,212,0.1)" : ACCENT,
            border: "none", borderRadius: 8, padding: "11px 20px",
            color: loading || !input.trim() ? "rgba(0,245,212,0.4)" : "#000",
            fontSize: 13, fontWeight: 700, cursor: loading || !input.trim() ? "not-allowed" : "pointer",
            fontFamily: "'Space Mono', monospace", letterSpacing: "0.05em",
            transition: "all 0.2s",
          }}>
          {loading ? "..." : "SEND →"}
        </button>
      </div>
    </div>
  );
};

const EmbeddingsViz = ({ data }) => {
  const clusterLabels = ["Cluster A\nNLP Tasks", "Cluster B\nVision", "Cluster C\nRL Agents", "Cluster D\nTabular"];
  return (
    <div style={{ ...GLASS, padding: "24px" }}>
      <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 16, letterSpacing: "0.1em" }}>
        EMBEDDING SPACE — t-SNE Projection (2D)
      </div>
      <ResponsiveContainer width="100%" height={280}>
        <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
          <XAxis dataKey="x" type="number" domain={[0, 100]} tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} />
          <YAxis dataKey="y" type="number" domain={[0, 100]} tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} />
          <ZAxis dataKey="z" range={[20, 120]} />
          <Tooltip cursor={{ strokeDasharray: "3 3" }}
            contentStyle={{ background: "rgba(10,12,20,0.95)", border: `1px solid ${ACCENT}20`, borderRadius: 8 }}
            labelStyle={{ color: ACCENT }} itemStyle={{ color: "rgba(255,255,255,0.7)" }}
          />
          {[0, 1, 2, 3].map(ci => (
            <Scatter key={ci} name={`Cluster ${["A","B","C","D"][ci]}`}
              data={data.filter(d => d.cluster === ci)}
              fill={CLUSTER_COLORS[ci]} fillOpacity={0.75}
            />
          ))}
        </ScatterChart>
      </ResponsiveContainer>
      <div style={{ display: "flex", gap: 20, marginTop: 12, flexWrap: "wrap" }}>
        {["NLP Tasks", "Vision", "RL Agents", "Tabular"].map((label, i) => (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: "rgba(255,255,255,0.5)" }}>
            <div style={{ width: 10, height: 10, borderRadius: "50%", background: CLUSTER_COLORS[i] }} />
            {label}
          </div>
        ))}
      </div>
    </div>
  );
};

export default function App() {
  const [activeTab, setActiveTab] = useState("Overview");
  const [trainingData] = useState(generateTrainingData);
  const [scatterData] = useState(generateScatterData);
  const [selectedMetric, setSelectedMetric] = useState("accuracy");
  const [epoch, setEpoch] = useState(50);

  const currentEpoch = trainingData[epoch - 1];

  const customTooltipStyle = {
    contentStyle: { background: "rgba(10,12,20,0.95)", border: `1px solid ${ACCENT}30`, borderRadius: 8, fontSize: 12 },
    labelStyle: { color: ACCENT }, itemStyle: { color: "rgba(255,255,255,0.7)" }
  };

  return (
    <div style={{
      minHeight: "100vh",
      background: "#060810",
      color: "rgba(255,255,255,0.88)",
      fontFamily: "'Inter', -apple-system, sans-serif",
      position: "relative",
      overflow: "hidden",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600;700&display=swap');
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
        @keyframes bounce { 0%,80%,100%{transform:translateY(0)} 40%{transform:translateY(-6px)} }
        @keyframes scan { 0%{transform:translateY(-100%)} 100%{transform:translateY(100vh)} }
        @keyframes float { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-8px)} }
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 4px; height: 4px; }
        ::-webkit-scrollbar-track { background: rgba(255,255,255,0.03); }
        ::-webkit-scrollbar-thumb { background: rgba(0,245,212,0.3); border-radius: 2px; }
        input::placeholder { color: rgba(255,255,255,0.25) !important; }
      `}</style>

      {/* Grid background */}
      <div style={{
        position: "fixed", inset: 0, zIndex: 0, pointerEvents: "none",
        backgroundImage: `linear-gradient(rgba(0,245,212,0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(0,245,212,0.03) 1px, transparent 1px)`,
        backgroundSize: "40px 40px",
      }} />

      {/* Glow orbs */}
      <div style={{
        position: "fixed", top: "-20%", left: "60%", width: 500, height: 500,
        borderRadius: "50%", background: `radial-gradient(circle, ${PURPLE}20 0%, transparent 70%)`,
        zIndex: 0, pointerEvents: "none"
      }} />
      <div style={{
        position: "fixed", bottom: "10%", left: "-5%", width: 400, height: 400,
        borderRadius: "50%", background: `radial-gradient(circle, ${ACCENT}12 0%, transparent 70%)`,
        zIndex: 0, pointerEvents: "none"
      }} />

      {/* Scanline */}
      <div style={{
        position: "fixed", top: 0, left: 0, right: 0, height: 2,
        background: `linear-gradient(90deg, transparent, ${ACCENT}60, transparent)`,
        animation: "scan 8s linear infinite", zIndex: 1, pointerEvents: "none", opacity: 0.4
      }} />

      <div style={{ position: "relative", zIndex: 2, maxWidth: 1200, margin: "0 auto", padding: "24px 20px" }}>

        {/* Header */}
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 32, flexWrap: "wrap", gap: 12 }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 4 }}>
              <div style={{
                width: 36, height: 36, borderRadius: 8,
                background: `linear-gradient(135deg, ${ACCENT}33, ${PURPLE}33)`,
                border: `1px solid ${ACCENT}40`,
                display: "flex", alignItems: "center", justifyContent: "center",
                fontSize: 18,
              }}>⬡</div>
              <h1 style={{
                margin: 0, fontSize: 22, fontWeight: 700, letterSpacing: "-0.02em",
                fontFamily: "'Space Mono', monospace",
                background: `linear-gradient(135deg, #fff 40%, ${ACCENT})`,
                WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent"
              }}>
                NEXUS ML PLATFORM
              </h1>
            </div>
            <div style={{ fontSize: 12, color: "rgba(255,255,255,0.35)", letterSpacing: "0.12em", paddingLeft: 48 }}>
              INTELLIGENT MODEL ANALYTICS & AI RESEARCH SUITE
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <div style={{
              padding: "6px 14px", borderRadius: 20, fontSize: 11, fontFamily: "'Space Mono', monospace",
              background: "rgba(0,245,212,0.08)", border: `1px solid ${ACCENT}30`, color: ACCENT,
              letterSpacing: "0.08em"
            }}>
              ● LIVE
            </div>
            <div style={{
              padding: "6px 14px", borderRadius: 20, fontSize: 11,
              background: "rgba(255,255,255,0.05)", border: "1px solid rgba(255,255,255,0.1)",
              color: "rgba(255,255,255,0.5)"
            }}>v2.4.1</div>
          </div>
        </div>

        {/* Tabs */}
        <div style={{ display: "flex", gap: 4, marginBottom: 28, background: "rgba(255,255,255,0.03)", padding: 4, borderRadius: 10, flexWrap: "wrap" }}>
          {TABS.map(tab => (
            <button key={tab} onClick={() => setActiveTab(tab)}
              style={{
                flex: "1 1 auto", padding: "9px 16px", borderRadius: 7, border: "none",
                background: activeTab === tab ? `rgba(0,245,212,0.12)` : "transparent",
                color: activeTab === tab ? ACCENT : "rgba(255,255,255,0.45)",
                fontSize: 12, fontWeight: activeTab === tab ? 600 : 400,
                cursor: "pointer", letterSpacing: "0.06em", fontFamily: "'Space Mono', monospace",
                transition: "all 0.2s",
                borderBottom: activeTab === tab ? `1px solid ${ACCENT}` : "1px solid transparent",
              }}>
              {tab.toUpperCase()}
            </button>
          ))}
        </div>

        {/* Overview Tab */}
        {activeTab === "Overview" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 12 }}>
              <MetricCard label="Best Accuracy" value="97.3" unit="%" delta={0.4} color={ACCENT} />
              <MetricCard label="Models Deployed" value="5" unit="active" color={BLUE} />
              <MetricCard label="Avg Latency" value="15.4" unit="ms" delta={-2.1} color={PURPLE} />
              <MetricCard label="Training Epochs" value="50" unit="complete" color={ACCENT2} />
              <MetricCard label="Dataset Size" value="2.4M" unit="samples" color={ACCENT} />
              <MetricCard label="GPU Utilization" value="94" unit="%" delta={3} color={BLUE} />
            </div>

            <NeuralNetViz />

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 20 }}>
              <div style={{ ...GLASS, padding: "24px" }}>
                <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 16, letterSpacing: "0.1em" }}>
                  ACCURACY OVER TIME
                </div>
                <ResponsiveContainer width="100%" height={180}>
                  <AreaChart data={trainingData.slice(0, 30)}>
                    <defs>
                      <linearGradient id="accGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor={ACCENT} stopOpacity={0.3} />
                        <stop offset="95%" stopColor={ACCENT} stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                    <XAxis dataKey="epoch" tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} domain={[50, 100]} />
                    <Tooltip {...customTooltipStyle} />
                    <Area type="monotone" dataKey="valAcc" stroke={ACCENT} strokeWidth={2} fill="url(#accGrad)" name="Val Acc %" />
                    <Area type="monotone" dataKey="trainAcc" stroke={BLUE} strokeWidth={1.5} fill="none" strokeDasharray="4 2" name="Train Acc %" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              <div style={{ ...GLASS, padding: "24px" }}>
                <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 16, letterSpacing: "0.1em" }}>
                  MODEL PERFORMANCE RADAR
                </div>
                <ResponsiveContainer width="100%" height={180}>
                  <RadarChart data={radarData}>
                    <PolarGrid stroke="rgba(255,255,255,0.08)" />
                    <PolarAngleAxis dataKey="metric" tick={{ fill: "rgba(255,255,255,0.4)", fontSize: 10 }} />
                    <Radar name="Model A" dataKey="A" stroke={ACCENT} fill={ACCENT} fillOpacity={0.15} strokeWidth={2} />
                    <Radar name="Baseline" dataKey="B" stroke={ACCENT2} fill={ACCENT2} fillOpacity={0.1} strokeWidth={1.5} />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <ConfusionMatrix />
          </div>
        )}

        {/* Training Tab */}
        {activeTab === "Training" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 12 }}>
              <MetricCard label="Current Epoch" value={epoch} unit={`/ 50`} color={ACCENT} />
              <MetricCard label="Train Loss" value={currentEpoch?.trainLoss.toFixed(3)} color={ACCENT2} />
              <MetricCard label="Val Loss" value={currentEpoch?.valLoss.toFixed(3)} color={BLUE} />
              <MetricCard label="Val Accuracy" value={currentEpoch?.valAcc.toFixed(1)} unit="%" color={ACCENT} />
            </div>

            <div style={{ ...GLASS, padding: "24px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16, flexWrap: "wrap", gap: 8 }}>
                <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", letterSpacing: "0.1em" }}>
                  LOSS CURVES — Training vs Validation
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  {["trainLoss", "valLoss"].map((k) => (
                    <div key={k} style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, color: "rgba(255,255,255,0.5)" }}>
                      <div style={{ width: k === "trainLoss" ? 16 : 10, height: 2, background: k === "trainLoss" ? ACCENT : ACCENT2 }} />
                      {k === "trainLoss" ? "Train" : "Validation"}
                    </div>
                  ))}
                </div>
              </div>
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={trainingData.slice(0, epoch)}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                  <XAxis dataKey="epoch" tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} label={{ value: "Epoch", position: "insideBottom", offset: -2, fill: "rgba(255,255,255,0.25)", fontSize: 10 }} />
                  <YAxis tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} />
                  <Tooltip {...customTooltipStyle} />
                  <Line type="monotone" dataKey="trainLoss" stroke={ACCENT} strokeWidth={2} dot={false} name="Train Loss" />
                  <Line type="monotone" dataKey="valLoss" stroke={ACCENT2} strokeWidth={2} dot={false} strokeDasharray="5 3" name="Val Loss" />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 20 }}>
              <div style={{ ...GLASS, padding: "24px" }}>
                <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 16, letterSpacing: "0.1em" }}>
                  ACCURACY CURVES
                </div>
                <ResponsiveContainer width="100%" height={180}>
                  <LineChart data={trainingData.slice(0, epoch)}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                    <XAxis dataKey="epoch" tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} domain={[20, 100]} />
                    <Tooltip {...customTooltipStyle} />
                    <Line type="monotone" dataKey="trainAcc" stroke={BLUE} strokeWidth={2} dot={false} name="Train Acc" />
                    <Line type="monotone" dataKey="valAcc" stroke={ACCENT} strokeWidth={2} dot={false} name="Val Acc" />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div style={{ ...GLASS, padding: "24px" }}>
                <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 16, letterSpacing: "0.1em" }}>
                  LEARNING RATE SCHEDULE
                </div>
                <ResponsiveContainer width="100%" height={180}>
                  <AreaChart data={trainingData.slice(0, epoch)}>
                    <defs>
                      <linearGradient id="lrGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor={PURPLE} stopOpacity={0.4} />
                        <stop offset="95%" stopColor={PURPLE} stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                    <XAxis dataKey="epoch" tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={v => v.toExponential(1)} />
                    <Tooltip {...customTooltipStyle} formatter={v => [v.toExponential(4), "LR"]} />
                    <Area type="monotone" dataKey="lr" stroke={PURPLE} fill="url(#lrGrad)" strokeWidth={2} name="Learning Rate" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div style={{ ...GLASS, padding: "20px" }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
                <span style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", letterSpacing: "0.1em" }}>EPOCH SCRUBBER</span>
                <span style={{ fontFamily: "'Space Mono', monospace", fontSize: 14, color: ACCENT }}>Epoch {epoch} / 50</span>
              </div>
              <input type="range" min={1} max={50} value={epoch} onChange={e => setEpoch(+e.target.value)}
                style={{ width: "100%", marginTop: 12, accentColor: ACCENT, cursor: "pointer" }} />
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "rgba(255,255,255,0.25)", marginTop: 4 }}>
                <span>Epoch 1</span><span>Epoch 50</span>
              </div>
            </div>
          </div>
        )}

        {/* Models Tab */}
        {activeTab === "Models" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
              {["accuracy", "f1", "latency"].map(m => (
                <button key={m} onClick={() => setSelectedMetric(m)}
                  style={{
                    padding: "7px 16px", borderRadius: 20, border: "none", fontSize: 11,
                    background: selectedMetric === m ? ACCENT : "rgba(255,255,255,0.05)",
                    color: selectedMetric === m ? "#000" : "rgba(255,255,255,0.5)",
                    cursor: "pointer", fontFamily: "'Space Mono', monospace", fontWeight: selectedMetric === m ? 700 : 400,
                    letterSpacing: "0.08em", transition: "all 0.2s",
                  }}>
                  {m.toUpperCase()}
                </button>
              ))}
            </div>

            <div style={{ ...GLASS, padding: "24px" }}>
              <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 20, letterSpacing: "0.1em" }}>
                MODEL COMPARISON — {selectedMetric.toUpperCase()}
              </div>
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={MODELS} layout="vertical" margin={{ left: 80 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" horizontal={false} />
                  <XAxis type="number" tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} />
                  <YAxis type="category" dataKey="name" tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 11 }} axisLine={false} tickLine={false} width={80} />
                  <Tooltip {...customTooltipStyle} />
                  <Bar dataKey={selectedMetric} fill={ACCENT} radius={[0, 4, 4, 0]}
                    label={{ position: "right", fill: ACCENT, fontSize: 11, fontFamily: "'Space Mono', monospace" }} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {MODELS.map((m, i) => (
                <div key={m.id} style={{
                  ...GLASS, padding: "18px 22px",
                  display: "flex", alignItems: "center", gap: 20, flexWrap: "wrap",
                  borderLeft: `3px solid ${CLUSTER_COLORS[i % 4]}`,
                  transition: "all 0.2s",
                }}
                  onMouseEnter={e => { e.currentTarget.style.background = "rgba(255,255,255,0.06)"; }}
                  onMouseLeave={e => { e.currentTarget.style.background = GLASS.background; }}>
                  <div style={{ flex: "1 1 160px" }}>
                    <div style={{ fontSize: 14, fontWeight: 600, marginBottom: 4 }}>{m.name}</div>
                    <div style={{ fontSize: 11, color: "rgba(255,255,255,0.4)", fontFamily: "'Space Mono', monospace" }}>
                      {m.type} · {m.params} params
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 24, flexWrap: "wrap" }}>
                    {[["Accuracy", m.accuracy + "%"], ["F1-Score", m.f1 + "%"], ["Latency", m.latency + "ms"]].map(([k, v]) => (
                      <div key={k} style={{ textAlign: "center" }}>
                        <div style={{ fontSize: 18, fontWeight: 700, color: ACCENT, fontFamily: "'Space Mono', monospace" }}>{v}</div>
                        <div style={{ fontSize: 10, color: "rgba(255,255,255,0.35)", marginTop: 2 }}>{k}</div>
                      </div>
                    ))}
                  </div>
                  <div style={{
                    padding: "4px 12px", borderRadius: 12, fontSize: 10, fontFamily: "'Space Mono', monospace",
                    background: "rgba(0,245,212,0.08)", border: `1px solid ${ACCENT}20`, color: ACCENT
                  }}>DEPLOYED</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* AI Assistant Tab */}
        {activeTab === "AI Assistant" && (
          <div>
            <div style={{ marginBottom: 16, fontSize: 13, color: "rgba(255,255,255,0.45)", lineHeight: 1.6 }}>
              Live AI assistant powered by the Claude API. Ask technical ML questions, request paper summaries, debug model architectures, or explore best practices.
            </div>
            <AIAssistant />
          </div>
        )}

        {/* Embeddings Tab */}
        {activeTab === "Embeddings" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 12 }}>
              <MetricCard label="Embedding Dim" value="768" color={ACCENT} />
              <MetricCard label="Vocab Size" value="50K" color={BLUE} />
              <MetricCard label="Clusters" value="4" color={PURPLE} />
              <MetricCard label="Silhouette Score" value="0.74" color={ACCENT2} />
            </div>

            <EmbeddingsViz data={scatterData} />

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 20 }}>
              <div style={{ ...GLASS, padding: "24px" }}>
                <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 16, letterSpacing: "0.1em" }}>
                  COSINE SIMILARITY DISTRIBUTION
                </div>
                <ResponsiveContainer width="100%" height={180}>
                  <BarChart data={Array.from({ length: 20 }, (_, i) => ({
                    x: ((i / 20 - 0.5) * 2).toFixed(1),
                    count: Math.round(50 * Math.exp(-Math.pow((i - 14) / 4, 2)) + Math.random() * 5)
                  }))}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                    <XAxis dataKey="x" tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 9 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: "rgba(255,255,255,0.25)", fontSize: 10 }} axisLine={false} tickLine={false} />
                    <Tooltip {...customTooltipStyle} />
                    <Bar dataKey="count" fill={PURPLE} radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div style={{ ...GLASS, padding: "24px" }}>
                <div style={{ fontSize: 12, color: "rgba(255,255,255,0.45)", marginBottom: 20, letterSpacing: "0.1em" }}>
                  CLUSTER COHESION SCORES
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  {["NLP Tasks", "Vision", "RL Agents", "Tabular"].map((name, i) => {
                    const score = [0.82, 0.76, 0.69, 0.88][i];
                    return (
                      <div key={i}>
                        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 5 }}>
                          <span style={{ color: "rgba(255,255,255,0.6)" }}>{name}</span>
                          <span style={{ fontFamily: "'Space Mono', monospace", color: CLUSTER_COLORS[i] }}>{score}</span>
                        </div>
                        <div style={{ height: 4, background: "rgba(255,255,255,0.06)", borderRadius: 2, overflow: "hidden" }}>
                          <div style={{
                            height: "100%", width: `${score * 100}%`,
                            background: CLUSTER_COLORS[i], borderRadius: 2,
                            transition: "width 1s ease"
                          }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Footer */}
        <div style={{
          marginTop: 40, paddingTop: 20, borderTop: "1px solid rgba(255,255,255,0.06)",
          display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8
        }}>
          <div style={{ fontSize: 11, color: "rgba(255,255,255,0.2)", fontFamily: "'Space Mono', monospace" }}>
            NEXUS ML PLATFORM v2.4.1 — Built with React · Recharts · Claude API
          </div>
          <div style={{ display: "flex", gap: 16 }}>
            {["PyTorch", "Transformers", "scikit-learn", "Claude API"].map(t => (
              <span key={t} style={{ fontSize: 10, color: "rgba(255,255,255,0.2)", fontFamily: "'Space Mono', monospace" }}>{t}</span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}