import { BoardPanel } from "./components/BoardPanel";
import { HealthStrip } from "./components/HealthStrip";
import { MappingEditor } from "./components/MappingEditor";
import { PredictPanel } from "./components/PredictPanel";

export default function App() {
  return (
    <>
      <HealthStrip />
      <main className="grid">
        <PredictPanel />
        <div className="col">
          <BoardPanel />
          <MappingEditor />
        </div>
      </main>
    </>
  );
}
