//
//  DependencyContainer.swift
//  RotationCorrection
//
//  Dependency injection container for the app.
//

import Foundation

/// Dependency injection container
final class DependencyContainer {
    static let shared = DependencyContainer()
    
    private init() {}
    
    // MARK: - Data Sources
    
    private lazy var photoKitDataSource: PhotoKitDataSource = {
        PhotoKitDataSource()
    }()
    
    private lazy var coreMLDataSource: CoreMLDataSource = {
        CoreMLDataSource()
    }()
    
    // MARK: - Repositories
    
    private lazy var photoRepository: PhotoRepositoryProtocol = {
        PhotoRepositoryImpl(dataSource: photoKitDataSource)
    }()
    
    private lazy var rotationRepository: RotationRepositoryProtocol = {
        RotationRepositoryImpl(dataSource: coreMLDataSource)
    }()
    
    // MARK: - Use Cases
    
    func makeFetchPhotosUseCase() -> FetchPhotosUseCaseProtocol {
        FetchPhotosUseCase(repository: photoRepository)
    }
    
    func makePredictRotationUseCase() -> PredictRotationUseCaseProtocol {
        PredictRotationUseCase(repository: rotationRepository)
    }
    
    func makeApplyCorrectionUseCase() -> ApplyCorrectionUseCaseProtocol {
        ApplyCorrectionUseCase()
    }
    
    func makeSavePhotoUseCase() -> SavePhotoUseCaseProtocol {
        SavePhotoUseCase(repository: photoRepository)
    }
    
    // MARK: - ViewModels
    
    @MainActor
    func makeGalleryViewModel() -> GalleryViewModel {
        GalleryViewModel(
            fetchPhotosUseCase: makeFetchPhotosUseCase(),
            photoRepository: photoRepository
        )
    }
    
    @MainActor
    func makeEditorViewModel(for photo: Photo) -> EditorViewModel {
        EditorViewModel(
            photo: photo,
            fetchPhotosUseCase: makeFetchPhotosUseCase(),
            predictRotationUseCase: makePredictRotationUseCase(),
            applyCorrectionUseCase: makeApplyCorrectionUseCase(),
            savePhotoUseCase: makeSavePhotoUseCase()
        )
    }
}
