//
//  GalleryView.swift
//  RotationCorrection
//
//  View displaying the photo gallery grid.
//

import SwiftUI

/// View displaying photo gallery as a grid
struct GalleryView: View {
    @StateObject private var viewModel: GalleryViewModel
    @State private var selectedPhoto: Photo?
    
    private let columns = [
        GridItem(.adaptive(minimum: 100), spacing: 2)
    ]
    
    init(viewModel: GalleryViewModel) {
        _viewModel = StateObject(wrappedValue: viewModel)
    }
    
    var body: some View {
        NavigationStack {
            content
                .navigationTitle("Photos")
                .toolbar {
                    ToolbarItem(placement: .topBarTrailing) {
                        Button {
                            Task { await viewModel.refresh() }
                        } label: {
                            Image(systemName: "arrow.clockwise")
                        }
                        .disabled(viewModel.isLoading)
                    }
                }
                .sheet(item: $selectedPhoto) { photo in
                    EditorView(
                        viewModel: DependencyContainer.shared.makeEditorViewModel(for: photo)
                    )
                }
        }
        .task {
            await viewModel.loadPhotos()
        }
    }
    
    @ViewBuilder
    private var content: some View {
        if viewModel.isLoading && viewModel.photos.isEmpty {
            loadingView
        } else if let error = viewModel.errorMessage {
            errorView(error)
        } else if viewModel.photos.isEmpty {
            emptyView
        } else {
            photoGrid
        }
    }
    
    private var loadingView: some View {
        VStack(spacing: 16) {
            ProgressView()
                .scaleEffect(1.5)
            Text("Loading photos...")
                .foregroundStyle(.secondary)
        }
    }
    
    private func errorView(_ message: String) -> some View {
        VStack(spacing: 16) {
            Image(systemName: "exclamationmark.triangle")
                .font(.system(size: 48))
                .foregroundStyle(.orange)
            Text(message)
                .multilineTextAlignment(.center)
                .foregroundStyle(.secondary)
            Button("Try Again") {
                Task { await viewModel.loadPhotos() }
            }
            .buttonStyle(.borderedProminent)
        }
        .padding()
    }
    
    private var emptyView: some View {
        VStack(spacing: 16) {
            Image(systemName: "photo.on.rectangle.angled")
                .font(.system(size: 48))
                .foregroundStyle(.secondary)
            Text("No photos found")
                .font(.headline)
            Text("Take some photos or add images to your library")
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .padding()
    }
    
    private var photoGrid: some View {
        ScrollView {
            LazyVGrid(columns: columns, spacing: 2) {
                ForEach(viewModel.photos) { photo in
                    ImageGridItem(
                        image: viewModel.thumbnail(for: photo),
                        aspectRatio: Double(photo.pixelWidth) / Double(photo.pixelHeight)
                    )
                    .onTapGesture {
                        selectedPhoto = photo
                    }
                }
            }
            .padding(.horizontal, 2)
        }
        .refreshable {
            await viewModel.refresh()
        }
    }
}
