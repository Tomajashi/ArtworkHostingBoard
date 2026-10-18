import { createContext, useContext } from "react";

export const NoticeContext = createContext<(message: string) => void>(() => undefined);
export const useNotice = () => useContext(NoticeContext);
