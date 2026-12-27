import { useState } from "react";
import { BackgroundSlideshow } from "@/components/BackgroundSlideshow";
import { DeepSpaceBackground } from "@/components/DeepSpaceBackground";
import { SettingsDialog } from "@/components/SettingsDialog";
import { Sidebar } from "@/components/Sidebar";
import { useApplyTheme } from "@/hooks/useApplyTheme";
import { ChatPage } from "@/pages/ChatPage";
import { DocumentsPage } from "@/pages/DocumentsPage";
import { useAppStore } from "@/store/useAppStore";

export function App() {
  useApplyTheme();

  const activePage = useAppStore((s) => s.activePage);
  const orbGlowActive = useAppStore((s) => s.orbGlowActive);
  const setActivePage = useAppStore((s) => s.setActivePage);
  const setActiveSessionId = useAppStore((s) => s.setActiveSessionId);
  const [resetCounter, setResetCounter] = useState(0);

  const handleNewChat = () => {
    setActiveSessionId(null);
    setActivePage("chat");
    setResetCounter((c) => c + 1);
  };

  const handleSelectSession = (sessionId: string) => {
    setActiveSessionId(sessionId);
    setActivePage("chat");
  };

  return (
    <div className="relative flex h-dvh min-h-0 w-full overflow-hidden text-foreground">
      <BackgroundSlideshow />
      <DeepSpaceBackground orbActive={orbGlowActive} />

      <div className="relative z-10 flex h-full min-h-0 w-full overflow-hidden">
        <Sidebar onNewChat={handleNewChat} onSelectSession={handleSelectSession} />
        <div className="min-h-0 min-w-0 flex-1 overflow-hidden">
          {activePage === "documents" ? (
            <DocumentsPage />
          ) : (
            <ChatPage resetCounter={resetCounter} onNewChat={handleNewChat} />
          )}
        </div>
      </div>

      <SettingsDialog onHistoryCleared={handleNewChat} />
    </div>
  );
}

export default App;
