// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.

import {createRoot} from "react-dom/client";

import {App, showsMetrics} from "./app.tsx";
import {Session} from "./session.ts";

const session = new Session(() => !showsMetrics());
window.addEventListener("pagehide", session.leave);
createRoot(document.getElementById("root")!).render(<App session={session}/>);
void session.start();
