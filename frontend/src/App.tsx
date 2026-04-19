import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import rehypeHighlight from 'rehype-highlight';
import 'highlight.js/styles/github.css';
import './index.css';

interface ToolCall {
  tool_name: string;
  input: Record<string, any>;
  output: any;
  success: boolean;
  error?: string;
  note?: string;
}

interface AgentError {
  code: string;
  message: string;
  detail?: string;
}

interface AgentResponse {
  success: boolean;
  query: string;
  data?: any;
  error?: AgentError;
  tool_calls: ToolCall[];
  iterations: number;
  summary?: string;
}

interface Message {
  id: string;
  role: 'user' | 'agent';
  content: string;
  rawData?: any;
  tool_calls?: ToolCall[];
  error?: AgentError;
  loading?: boolean;
}

function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isTyping]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isTyping) return;

    const userQuery = input.trim();
    const newUserMsg: Message = {
      id: Date.now().toString(),
      role: 'user',
      content: userQuery,
    };

    setMessages((prev) => [...prev, newUserMsg]);
    setInput('');
    setIsTyping(true);

    try {
      const response = await fetch('http://localhost:8000/research', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: userQuery }),
      });

      if (!response.ok) {
        throw new Error('Network response was not ok');
      }

      const data: AgentResponse = await response.json();

      const newAgentMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: 'agent',
        content: data.summary || "Task completed.",
        rawData: data.data,
        tool_calls: data.tool_calls,
        error: data.error,
      };

      setMessages((prev) => [...prev, newAgentMsg]);
    } catch (error) {
      console.error('Error fetching research response:', error);
      const errorMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: 'agent',
        content: 'An error occurred while fetching the response.',
        error: { code: 'NETWORK_ERROR', message: String(error) },
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsTyping(false);
    }
  };

  return (
    <div className="flex h-screen bg-white text-black font-sans selection:bg-black selection:text-white">
      {/* Sidebar Area - Hidden on small screens, expands nicely on large */}
      <aside className="w-64 flex-shrink-0 bg-[#f9f9f9] border-r border-[#e5e5e5] p-4 flex flex-col hidden md:flex transition-all duration-300">
        <button 
          onClick={() => setMessages([])}
          className="w-full py-3 px-4 flex items-center justify-center gap-2 rounded-lg bg-transparent border border-[#e5e5e5] hover:bg-[#e5e5e5] hover:text-black transition-all duration-200 text-sm font-medium tracking-wide shadow-sm"
        >
          <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
          New Chat
        </button>
        <div className="flex-1 mt-6 overflow-y-auto">
          <p className="text-xs font-semibold text-[#666666] uppercase tracking-wider mb-3 px-2">Recent</p>
          {/* List of chats would go here */}
          <div className="text-sm text-[#666666] px-2 italic">No recent chats.</div>
        </div>
        <div className="pt-4 border-t border-[#e5e5e5]">
          <div className="flex items-center gap-3 px-2">
            <div className="w-8 h-8 rounded-full bg-black shadow-sm"></div>
            <span className="text-sm font-medium text-black">User</span>
          </div>
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="flex-1 flex flex-col relative w-full overflow-hidden">
        
        {/* Header (Visible mostly on mobile) */}
        <header className="h-14 flex items-center justify-between px-4 border-b border-[#e5e5e5] md:border-transparent bg-white/80 backdrop-blur-md sticky top-0 z-10 w-full">
          <div className="font-semibold tracking-wide text-lg text-black">Research Agent</div>
        </header>

        {/* Conversation View */}
        <div className="flex-1 overflow-y-auto w-full scroll-smooth">
          {messages.length === 0 ? (
            <div className="flex flex-col items-center justify-center h-full px-6">
              <div className="w-16 h-16 bg-black rounded-xl flex items-center justify-center shadow-md mb-8">
                <svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"><path d="m16 21 5-5-5-5"/><path d="M21 16H9a9 9 0 0 1-9-9V5"/></svg>
              </div>
              <h1 className="text-3xl font-bold text-black mb-2">How can I help you?</h1>
              <p className="text-[#666666] text-center max-w-md">I am your research assistant. Ask me anything and I'll find the information you need using my specialized tools.</p>
            </div>
          ) : (
            <div className="pb-32 pt-6 w-full max-w-4xl mx-auto px-4 md:px-0">
              {messages.map((msg) => (
                <div key={msg.id} className={`flex gap-4 mb-8 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  {msg.role === 'agent' && (
                    <div className="w-8 h-8 rounded-full border border-[#e5e5e5] bg-white flex items-center justify-center flex-shrink-0 shadow-sm mt-1">
                      <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="4 7 4 4 20 4 20 7"/><line x1="9" y1="20" x2="15" y2="20"/><line x1="12" y1="4" x2="12" y2="20"/></svg>
                    </div>
                  )}

                  <div className={`max-w-[85%] rounded-2xl px-5 py-4 shadow-sm relative group ${
                    msg.role === 'user' 
                      ? 'bg-[#f0f0f0] border border-[#e5e5e5] text-black' 
                      : 'bg-transparent pl-2 text-black'
                  }`}>
                    {/* Main Message Content */}
                    <div className="prose prose-p:leading-relaxed prose-pre:bg-[#f9f9f9] prose-pre:border prose-pre:border-[#e5e5e5] prose-pre:text-black max-w-none text-[15px] whitespace-pre-wrap leading-relaxed">
                      {msg.content}
                    </div>

                    {/* Raw Full Output Data — rendered as Markdown */}
                    {msg.rawData && (
                      <div className="mt-3 prose prose-sm max-w-none
                        prose-headings:font-semibold prose-headings:text-black
                        prose-h1:text-xl prose-h2:text-lg prose-h3:text-base
                        prose-p:text-[15px] prose-p:leading-relaxed prose-p:text-black
                        prose-li:text-[15px] prose-li:text-black
                        prose-strong:text-black prose-strong:font-semibold
                        prose-code:text-[13px] prose-code:bg-[#f0f0f0] prose-code:px-1.5 prose-code:py-0.5 prose-code:rounded prose-code:font-mono prose-code:text-black prose-code:before:content-none prose-code:after:content-none
                        prose-pre:bg-[#f9f9f9] prose-pre:border prose-pre:border-[#e5e5e5] prose-pre:rounded-xl prose-pre:p-4 prose-pre:overflow-x-auto
                        prose-blockquote:border-l-4 prose-blockquote:border-[#e5e5e5] prose-blockquote:pl-4 prose-blockquote:text-[#666666] prose-blockquote:not-italic
                        prose-hr:border-[#e5e5e5]
                        prose-a:text-black prose-a:underline
                        prose-table:text-sm prose-th:bg-[#f0f0f0] prose-th:px-3 prose-th:py-2 prose-td:px-3 prose-td:py-2 prose-td:border prose-td:border-[#e5e5e5]">
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm]}
                          rehypePlugins={[rehypeHighlight]}
                        >
                          {typeof msg.rawData === 'string' ? msg.rawData : JSON.stringify(msg.rawData, null, 2)}
                        </ReactMarkdown>
                      </div>
                    )}

                    {/* Error display if agent encountered an error */}
                    {msg.error && (
                      <div className="mt-4 p-4 rounded-xl bg-red-50 border border-red-200 text-red-600 text-sm">
                        <div className="font-semibold flex items-center gap-2 mb-1">
                          <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                          {msg.error.code}
                        </div>
                        <p>{msg.error.message}</p>
                        {msg.error.detail && <p className="mt-1 opacity-80 text-xs">{msg.error.detail}</p>}
                      </div>
                    )}

                    {/* Tool Calls Accordion */}
                    {msg.tool_calls && msg.tool_calls.length > 0 && (
                      <div className="mt-5 space-y-3">
                        <p className="text-xs font-semibold text-[#666666] uppercase tracking-wide flex items-center gap-2">
                          <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>
                          Steps Taken ({msg.tool_calls.length})
                        </p>
                        <div className="flex flex-col gap-2">
                          {msg.tool_calls.map((tool, idx) => (
                            <details key={idx} className="group/details bg-white border border-[#e5e5e5] rounded-xl overflow-hidden shadow-sm cursor-pointer select-none">
                              <summary className="px-4 py-3 text-sm font-medium text-black flex items-center justify-between hover:bg-[#f9f9f9] transition-colors">
                                <div className="flex items-center gap-2">
                                  {tool.success ? (
                                    <svg className="text-black" xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
                                  ) : (
                                    <svg className="text-red-500" xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>
                                  )}
                                  <span className="font-mono bg-[#f0f0f0] px-2 py-0.5 rounded text-xs">{tool.tool_name}</span>
                                </div>
                                <svg className="w-4 h-4 text-[#666666] group-open/details:rotate-180 transition-transform" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>
                              </summary>
                              <div className="p-4 border-t border-[#e5e5e5] bg-white text-sm overflow-x-auto">
                                <div className="mb-3">
                                  <div className="text-xs text-[#666666] mb-1 font-semibold">Input:</div>
                                  <pre className="text-black text-xs bg-[#f9f9f9] p-2 rounded-md font-mono border border-[#e5e5e5]">{JSON.stringify(tool.input, null, 2)}</pre>
                                </div>
                                <div>
                                  <div className="text-xs text-[#666666] mb-1 font-semibold">Output:</div>
                                  <pre className="text-black text-xs bg-[#f9f9f9] p-2 rounded-md font-mono border border-[#e5e5e5] whitespace-pre-wrap">{typeof tool.output === 'object' ? JSON.stringify(tool.output, null, 2) : String(tool.output)}</pre>
                                </div>
                                {tool.error && (
                                  <div className="mt-3 text-red-600 text-xs bg-red-50 p-2 rounded-md border border-red-200">
                                    Error: {tool.error}
                                  </div>
                                )}
                              </div>
                            </details>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                  
                  {msg.role === 'user' && (
                    <div className="w-8 h-8 rounded-full bg-black flex-shrink-0 shadow-sm mt-1"></div>
                  )}
                </div>
              ))}
              
              {/* Typing Indicator */}
              {isTyping && (
                <div className="flex gap-4 mb-8 justify-start">
                  <div className="w-8 h-8 rounded-full border border-[#e5e5e5] bg-white flex items-center justify-center flex-shrink-0 shadow-sm mt-1">
                    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="4 7 4 4 20 4 20 7"/><line x1="9" y1="20" x2="15" y2="20"/><line x1="12" y1="4" x2="12" y2="20"/></svg>
                  </div>
                  <div className="bg-transparent pl-2 flex items-center">
                    <div className="flex gap-1.5 px-3 py-4">
                      <div className="w-2 h-2 rounded-full bg-black animate-bounce" style={{animationDelay: '0ms'}}></div>
                      <div className="w-2 h-2 rounded-full bg-black animate-bounce" style={{animationDelay: '150ms'}}></div>
                      <div className="w-2 h-2 rounded-full bg-black animate-bounce" style={{animationDelay: '300ms'}}></div>
                    </div>
                  </div>
                </div>
              )}
              
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* Input Area */}
        <div className="absolute bottom-0 left-0 w-full bg-gradient-to-t from-white via-white/95 to-transparent pt-10 pb-6 px-4 md:px-0 z-20">
          <div className="max-w-3xl mx-auto relative w-full">
            <form 
              onSubmit={handleSubmit}
              className="relative flex items-end bg-[#f9f9f9] border border-[#e5e5e5] rounded-2xl p-2 shadow-lg focus-within:border-black focus-within:ring-1 focus-within:ring-black transition-all duration-300"
            >
              <textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit(e);
                  }
                }}
                placeholder="Ask the research agent..."
                disabled={isTyping}
                className="w-full max-h-48 min-h-[52px] bg-transparent text-black border-none focus:ring-0 resize-none px-4 py-3.5 outline-none placeholder-[#666666]/70 text-[15px] scrollbar-thin overflow-y-auto disabled:opacity-50 disabled:cursor-not-allowed"
                rows={1}
              />
              <button 
                type="submit" 
                disabled={!input.trim() || isTyping}
                className="mb-1.5 mr-2 rounded-xl bg-black p-2.5 text-white shadow-md transition-transform hover:scale-105 active:scale-95 disabled:opacity-50 disabled:scale-100 disabled:cursor-not-allowed flex-shrink-0"
              >
                <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>
              </button>
            </form>
            <div className="text-center mt-3 text-xs text-[#666666]">
              Research Agent may take some time depending on the requested tools.
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
